# Model object core

`src/objects.rs` is allocation-free Rust shared by the kernel service and a
Linux control. An Instance exclusively owns its Engine. Transports receive
session-bound, generation-checked Request handles, never arena addresses.
Admission reserves the complete image-declared host/device envelope. Output
completion and transport retirement are separate; uncertain device work is
quarantined rather than recycled. Engines implement load/reserve,
`run_batch(phase, work, outputs)`, release and unload. Batch size must reflect
the backend's actual ABI.

CPU contract checks (no GPU):

```sh
CARGO_TARGET_DIR=/workspaces/core-build/tests cargo test --manifest-path serve/core/Cargo.toml
```

The CPU engine is a deterministic contract fixture, not a model or performance
baseline. Retain/restore now has a fenced activation lifecycle below; training Jobs/Tasks,
device-reset recovery and adversarial isolation are not implemented. No C1/C2 acceptance
follows from these tests. The first engine binding targets existing AlpinDale
prefill/decode without changing its kernels.

## Kernel and Linux bindings

The GPU TCP service in Linux fork commit `379284c9b752` selects the object core
instead of `serve_core.c`. Its transport holds sockets and object handles;
only the Instance-private Engine acquires arenas or submits device work.
`modelos_gpu_run_phase` executes one fenced, unchanged AlpinDale decode or
64-token tensor-prefill quantum. The Rust core selects the next phase and
request. This replaces the service harness's resource and scheduling path;
it does not wrap its old domain scheduler. Existing GPU bootstrap/RM still
prepares the fixed image pool before service activation. On-demand loading,
exact unique physical-byte accounting and reusable device recovery remain open.

Use a private checkout of `yunwei37/linux` at that revision and the existing
qualified AlpinDale L1 build inputs. Install Rust **1.98.1**, its `rust-src`
component and the `x86_64-unknown-none` target. The freestanding build recompiles
`core` for the kernel's static, no-redzone, no-unwind ABI; bounds/invariant panics
trap immediately. It uses Cargo's unstable build-std support with this pinned
toolchain. It does not enable Linux's general Rust module infrastructure.

```sh
bash serve/core/build.sh /workspaces/core-linux
python3 serve/core/build-linux.py
flock /workspaces/gpu.lock python3 serve/core/smoke.py --policy deadline
flock /workspaces/gpu.lock python3 serve/core/smoke.py --linux --policy deadline
```

Repeat the last two commands with `--policy round-robin` for the policy ablation.
The smoke warms 128/128 once, checks a timed 128/128 request, then checks five
short streams arriving together on connections established before their scheduled
sends. Logs go to `/workspaces/logs/core/`, never Git.
This small cohort can reject a mechanism or catch regressions; it cannot certify
P99 capacity, energy or the paper performance target.

The Linux control runs the same Rust bridge and core in a process pinned to
CPU 0, with the same cubins/geometry, weight/header/RoPE bytes, per-request arena
capacity, phase granularity, SLO, greedy numerics and TCP frames. Both use a
four-vCPU, 8-GiB guest. CUDA Graph submission versus native QMD is the backend
submission difference under test; no kernels are changed. Linux uses a compact
poll loop; the kernel uses a transport thread and one scheduler worker.
The comparison measures this implementation pair, not all possible Linux tuning.
The Linux control covers submit, cancel, stats and drain; persistent-session
HELLO is not implemented there. The kernel retains persistent sessions. The
smoke uses a fresh connection per request on both sides.

Shared `serve/sources.env` still belongs to the service lane. Its pin and its
Makefile/source consistency checks need an owner update before the standard
shared builder selects the core. Engine/production-kernel handoff should export
`run_batch(phase, typed_work)` and completion fences; AlpinDale currently declares
`max_batch=1`. Prefix-sharing and tier-placement experiments need an engine that
exports checked KV/weight extents; training needs real Job/Task execution. No
unsupported sharing, tier transfer or optimizer progress is simulated as a result.


## Immutable KV prefix interface

`Instance::configure_prefix(enabled)` reserves the eighth arena for an immutable
64-token prefix and limits both enabled and disabled controls to seven Request
slots. A key includes the exact token IDs and trusted sharing scope, within the
pinned image/layout/adapter identity. The current node is one trusted service
sharing domain; the network cannot choose its scope. No authenticated multi-tenant
sharing is implied. Requests receive private KV copies, not shared mutable pages.

`Engine::prefix(Reserve | Publish | Restore | Release, typed_work)` is fenced.
Publication happens after the first 64-token prefill quantum and before decode
can transpose the KV. The cache owns 14 MiB of valid prefix data inside one
512-MiB arena reservation. Hits skip exactly one prefill quantum. Uncertain
copies quarantine ownership; a scope/token mismatch cannot hit. CPU contracts
cover these cases. Q60 restores this as a service feature; it is not an OS
performance result. The default Alpin mode remains explicit until GPU qualification.

The native path rebinds the **existing** `modelos_upload` cubin into 56 chained
copy nodes; no GPU instruction bytes change. KV begins at 8 modulo 16 bytes;
the aligned interior uses that vector-copy cubin and the two 8-byte edges per
plane use BAR reads/writes. This copies exactly the valid prefix, including
896 edge bytes, without pulling stale scratch/padding into another Request. Linux uses the same Rust policy
with a tuned CUDA D2D Graph. Copy mechanisms differ, so a positive OS claim would
need a matched-copy ablation too. A Linux match already rejects OS exclusivity.
Neither side shares physical prefix pages. `--prefix off` reserves identical
capacity while disabling reuse; `--prefix device` enables the policy:

```sh
bash serve/core/run-short.sh --linux --prefix off
bash serve/core/run-short.sh --linux --prefix device
bash serve/core/run-short.sh --prefix off
bash serve/core/run-short.sh --prefix device
```

The launcher never queues ahead of a kernels guest, releases gpu.lock after
one short guest and retains raw logs outside Git. Stats append prefix hits,
publications and skipped prompt tokens in the three formerly unused words.


## Strata Flash-Next baseline and native transfer

The baseline is the packaged, unchanged Strata 0.1.45.3 (`586dc5e`), GPTQ
NVFP4 pack `9b70ad3f`, stock Linux/NVIDIA 615.78.08, 24 vCPUs,
32-GB RTX 5090. The model is `qwen4_exp`, 48 layers, 512 experts, top-10,
125B main parameters, 6B active, plus the FP8 n-gram table. llama.cpp IQ2_XS
uses different weights/kernels and remains a separate control.

The target is resident routed experts in VRAM/RAM, with only cold n-gram rows
on disk (Q53/Q73). The older 32768-MiB NVFP4 disk-expert rows are retained as
rejected-placement observations; that tuning is stopped. `run-suite.py` first
runs an NVFP4 resident control with more RAM, then fixed BF16 quality. Its HTTP
shapes are 2048/16 C4 and 128/128 C1/C4. A public low-bit resident candidate
uses 32768 MiB. Every accepted cell requires zero runtime expert-file bytes;
resident fallback and incomplete token gates fail the run. The largest selected public
3-bit candidate is tried before smaller 3-bit and 2-bit formats.

Each guest queues on blocking `gpu.lock`, releases it on exit, and stops on
vendor `0xffff`. No priority polling or paused lock owner is used. The CPU
build lock prevents our conversion/compilation from overlapping measurement.

The primary boundary is `python -m serve.server --engine strata`, production
`/v1/chat/completions` HTTP/SSE over TCP, including production chat rendering
and tokenization. `strata-http-client.py` uses SGLang's chat request function
with one explicit SSE parser correction: ignore comment lines. Apply that
same client to every compared server. Timings and request construction remain
upstream; the original function hash is retained outside Git. Shapes count
full rendered input IDs. The shared chat prefix is retained and recorded;
actual engine outputs must contain the requested 16 or 128 IDs. HTTP prompts
ask for a long numbered sequence because the unchanged frontend stops on EOG
even when the engine stop gate is disabled. Earlier placement rows used their
original repeated-context prompts and are not a matched disk-cost pair. The native token-ID pipe
runs the same input IDs as a separately labelled engine-internal control.
`tools/strata_bench.py` remains an additional, differently shaped upstream run.

```sh
python3 serve/core/strata-prepare.py
disk=/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw
python3 serve/core/run-suite.py --disk "$disk"
# Public low-bit GGUF, existing Strata pack/MTP tools; all writes on the PVC:
python3 serve/core/strata-lowbit-prepare.py --quant UD-Q3_K_XL
# Wait for the NVFP4 control and preparation, then replace its unused local
# image and run the same HTTP/quality suite at 32768 MiB:
python3 serve/core/strata-resident-job.py --quant UD-Q3_K_XL \
  --end-marker /workspaces/build/core-strata/jobs/UNIQUE-ud-q3-k-xl.done
# Write that exact marker path into /workspaces/.agent-state/lanes/core.wait.
# Preparation, activation or guest failure also creates the end marker.
# Separate instrumented account, after selecting a resident profile:
python3 serve/core/strata-guest.py --disk "$disk" --mode http --activity \
  --length 2048 --clients 4
python3 serve/core/strata-account.py /workspaces/build/core-strata/runs/RUN-http
```

The one approved local image includes experts, PLE, dense/embedding and MTP,
so all serving model reads use g485's local disk through virtio-blk,
`cache=none`. Require its `READY` marker. Everything else stays under
`/workspaces`; no other file is placed in `/var/tmp/modelos-disk-tier/`.
The PVC pack image is the authorized restart backup, not the timed disk tier.
No results crossing the coordinator's 00:00–00:40 cleanup or using the earlier
network-backed disk qualify as this baseline. Raw runs never enter Git.
Preparation downloads into a mounted image, unmounting before `DISK_READY`;
optional complete file SHA checking is `STRATA_VERIFY_DOWNLOAD_SHA=1`.

Quality uses the preserved BF16 reference's exact rendered IDs and hard EOG
bans: 12 integer QA cases with eight outputs, 12 general generations with 16.
Production Strata permits those hard biases only with batching disabled.
Thus quality is HTTP C1, zero batch slots; it does not certify C4 parity.
Both narrow QA accuracy and exact generation agreement must be reported.
Exact-token agreement measures numerical sensitivity, not a quality failure rate.
Public low-bit GGUF also changes dense/PLE precision (the selected PLE is
Q4_0) and uses the production Q2_0 MTP pack. Quality therefore compares complete
packs, not expert quantization alone.
Input wall throughput and engine prefill throughput are separate fields; the
latter excludes reused IDs and sums production prompt_ms across requests.

The separate CUPTI account unions overlapping activity intervals in the actual
HTTP client window. It separates existing GPU doorbell/flag/handoff waits from compute,
with fused wait/copy kernels labelled separately,
DMA and mapped-copy kernels. It rejects dropped activities and uncalibrated
clocks. Outside-GPU time is an opportunity bound, not an OS speedup. Guest
block-sector bytes and busy time cover slightly wider observer brackets;
C4 per-request/token values are cohort means. Socket-write API time includes
Python/kernel work and is not pure TCP latency. DMA bytes omit mapped host
loads and custom mapped-copy bytes. RSS/board VRAM are not disjoint expert
placement. Source annotations count logical VRAM/RAM/file routes in both
prefill and decode; file routes may hit Linux's page cache, so physical block
reads remain separate. Unobserved device-only routing is explicitly marked.
For stream-all prefill, only the separate source observer reuses the production
D2H helper and stream synchronization to count device-only routes. Its byte/time
overhead is reported explicitly; baseline latency is untouched. The source-built resident IQ3_S account qualifies prefill/decode route coverage
and the same HTTP token gates; numerical rows are in docs/osdi/strata.md.
Mapped-load/custom-copy bytes and isolated TCP time remain unmeasured.

Strata already captures `pre[layer]` and `post[layer]` graphs around each
routing doorbell. Its CPU workers/placement decide expert pointers and counts
between them. The active MTP verifier also captures whole windows with GPU
wait kernels and live CPU doorbells; window/slot keys and dispatch-buffer
bindings must survive the transfer. Therefore native migration needs GPU segments plus dispatch,
CPU and I/O glue; a fixed whole-token recording cannot represent routing.
`strata-engine-build.py` creates a private annotated overlay. GPU and CPU
arithmetic sources are unchanged. Host memcpy/read publications and graph
identities call weak recorder hooks. Source-built controls remain separate
from the packaged baseline, and need their own token/quality qualification.

`strata-recorder-build.py` specializes the existing production recorder.
Explicit CUDA host banks/staging buffers use page hashes and a write journal,
without a same-sized shadow or per-doorbell full-bank scan. Read-only model
copies can record file IDs/offsets and the existing recorder hash instead of
weight payloads. CPU qualification reconstructs real model bytes from those
records without a second weight file. Full checkpoints
validate journal coverage; an omitted write fails capture. Small private
command buffers retain a bounded shadow. CPU qualification covers the journal;
GPU upload pages now retain immutable file references only when both source
file bytes and the ordinary production GPU checkpoint hash agree. Plain startup
staging and CUDA 13 batch copies are covered; unaligned edges, unknown writes
and changed GPU pages fall back to raw data. Capture has an 8-GiB aggregate
write budget and rejects write failures. Rejected recordings are removed after
the guest exits. Host ownership is resolved from the successful CUDA API's
returned range, at whole-page granularity; unrelated driver semaphore pools
stay bounded private state. Only owned pages require source journals. The
capture pins the production planner's unobserved PCIe fraction (0.55), since
recording a bandwidth probe measures recorder overhead. This is a capture
setting, not a latency result. Actual Strata capture and restoring host/device aliases remain
unqualified until the real-engine gate completes.
No GPU instructions are written by this lane.

`strata-activity-build.py` builds the host observer. `strata-native-job.py`
qualifies source quality and runs/joins the separate CUPTI HTTP account;
`strata-capture-job.py` queues one bounded 64/16 C1 capture with four slots.
Both write an end marker on failure or success for the lane waker. Capture
completion is not native replay or an LLM serving result.


`strata-storage-install.py` installs a thin read-only virtio-blk adapter into
a private trimmed kernel. It reuses Linux virtio PCI, vring, DMA scatterlists
and completion code with CONFIG_BLOCK off, no filesystem/page cache or user
helper. Requests own their descriptors/completions, support concurrent I/O and
use the negotiated scatter/gather limit. A four-reader component gate reaches
four outstanding requests and checks every buffer's CRC; this is not a tuned
disk-throughput result. g485's only NVMe is the host root device:
this path cannot establish direct physical NVMe-to-GPU DMA. That experiment
requires a separate device available for passthrough.

`strata-extents.py` compiles file offsets to immutable disk extents without
copying model bytes. `strata-image.c` reads those extents through an
Instance-private staging buffer, including sector-edge alignment; the CPU
expert component consumes this path and records actual completed block bytes.
`strata-bank.c` coalesces captured file references, reads them through that
path and validates the original recorder hashes before publishing the bank.
The same restored bank feeds the existing CPU expert in the component gate.
Raw mutable edges and full GPU alias/Engine binding remain pending.

`strata-cpu-build.py` links Strata's existing NVFP4 AVX2 expert, pinned ggml
Q8_0 quantizer and production musl expf into a kernel ABI object. Dedicated
pinned kernel threads run it inside `kernel_fpu_begin/end`; allocations and
block reads stay outside. The CPU component uses one real expert and a
synthetic activation, checking its 10240 output bytes against Linux linking
the identical object. It is not a generated LLM token or a full engine port.
`strata-storage-build.sh` installs/builds these components; the final kernel
passes the existing user-entry audit. `strata-storage-probe.py --cpu` is the
CPU-only milestone gate. All source/dependency/build output stays on the PVC.

The Image owns immutable file extents/tier identity; the Instance must own
mutable residency, pinned buffers and their generations/fences. Production
adaptive placement and the complete CPU pool still need native binding.
The CPU bridge also links the unmodified production IQ AVX2 implementation
for IQ gate/up with IQ4_NL down, including the public IQ3_S first layer.
`strata-iq-prepare.py` fetches only one real expert's existing byte ranges for
the component milestone. The fixed AVX2/no-gather configuration is identical
in the Linux control. Other mixed-format layers and the full production pool
still need binding; this subset is not a low-bit model Engine.

There is no native Strata Engine or ModelOS HTTP number yet. Linux already
supports pinned threads, O_DIRECT/threaded pread and adaptive expert placement;
none alone establishes OS value. A positive result must beat the strongest
same-kernel Linux substitute and identify required PTE/QMD, driver/RM or
kernel-lifetime control, including what a Linux patch would have to change.


## Startup boundaries (Q59)

Run `CORE_GUEST_MIB=24576 bash serve/core/run-short.sh` for ModelOS cold
VM-to-first-correct-token, and `bash serve/core/run-short.sh cold --system linux-core`
for the minimal same-cubin C process on stock Linux/driver/libcuda. For SGLang,
`bash serve/core/run-short.sh cold --profile eager` and `--profile graph-b1`
compare a tokenizer-free eager start with B1-only CUDA Graph capture. Both
skip optional server warmup; the first real request is still timed and checked. The parser
and flags are checked against the installed unmodified SGLang. Inputs are token
IDs; HTTP/TCP tokenization and TLS are outside the boundary.

All use four vCPUs and 24 GiB. Host model files are read before VM start; stock
guests explicitly prefetch weights before process launch. Guest prefetch is
included in VM-to-token, separately reported, and excluded from process-to-token.
SGLang uses local weights, offline mode, persistent compiler caches, eight active
Requests and 16,384 KV tokens. The fastest measured eligible profile is the
control, not an assertion that all possible tuning has been exhausted.

The stock guest starts a fresh process/context twice. Warm restart includes
termination/recreation after the first completed one-token request, with page
and compiler cache retained. ModelOS has no qualified service-restart operation:
`mos_stop` retires the sole Instance; socket reuse does not recreate the service.
Do not compare its reconnect latency to a full SGLang process restart. The cold
SGLang/model-image comparison has different arithmetic/initialization stacks;
the minimal C same-cubin control is needed before attributing the gap to the OS.
Logs and host-clock event timestamps go only to `/workspaces/logs/core-cold/`
and `/workspaces/logs/core/`. Kernels retain GPU priority, one guest per lock.


## Production admission and prefix parity (Q60)

`bash serve/core/production-build.sh PRIVATE_ROOT QUALIFIED_BUNDLE` reuses
serve's pushed production installer and unchanged submit/fence path. Core's
adapter edits only generated private sources, never serve/kernels tracked code.
The Rust table/event ABI supports up to 16 Requests; the admitted Image's
host/device budget and backend batch size cap actual arena IDs. Slots rotate
on retirement. A transport must allocate space for 16 `mos_event` entries.

For B4/B16, Rust selects new prefill work between fenced decode steps; no
transport or Engine cohort-ready wait controls admission. The existing captured
prefill still processes full physical rows. The adapter keeps each owner's
prompt at a stable row, recomputes the immutable prompt KV of still-live
Requests and preserves their separate decode suffix slots. Padded rows own
separate scratch slots. This conservative refill adds prefill work; it does
not pretend the captured kernels support arbitrary ragged prefill. Current
batched capture accepts only 128-token prompts. B16 integration is not yet GPU
qualified. Serve owns launch optimization; kernels owns additional prefill shapes.

For B1, `mos_prefix_layout(enabled, 3, 127, 0, 0)` moves the previously
engine-local three-token cache key and reuse decision into Rust. Zero extra
bytes denotes an already charged in-place Image pool with one mutable suffix;
core rejects this mode with concurrent writers. The backend receives only
Publish/Restore operations and the Request's resumed position. Full 128-token
prefill has no captured p3 frame and invalidates that cached key before it can
overwrite prefix KV. Scope/token mismatches cannot reuse it. The Alpin 64-token
private-copy feature from `2ec6f9c` remains available, without placement experiments.
This is a bounded cache entry, not a general multi-entry radix tree.

CPU milestone: 10 contracts pass, including 16-way refill while an older Request
decodes and in-place cache invalidation by an uncacheable full prefill. These
checks establish ownership behavior, not GPU correctness or throughput parity.
The B4 image builds and passes the final static user-entry audit. Native
production and restored Alpin cache smoke runs must pass before service
qualification. See the short results table in `docs/osdi/abstractions.md`.

Cold startup: one ModelOS VM reached its first correct token in **7.846 s**
(VM spawn through host token arrival, four vCPUs/24 GiB), with 576/576 exact
outputs across 128/128 plus five streams. The first stock control failed because
the guest explicitly mounted workspace read-only. The harness now mounts only
its workspace writable; the reference root stays read-only. Remaining cold
controls are requeued, yielding to serve and kernels. No comparative gain yet.


Feature gate commands (one short guest per lock, yielding to serve/kernels):

```sh
bash serve/core/run-short.sh production --root PRIVATE_B4_ROOT --mode continuous
bash serve/core/run-short.sh production --root PRIVATE_B1_ROOT --mode prefix
```

The continuous gate joins five short-output 128-token prompts while an older
128/128 Request is decoding, includes cancellation, checks every emitted token
against the qualified production snapshot and requires all reservations retired.
It cannot qualify the missing variable-length B4 prefill shapes. The B1 gate
checks 128/128 plus the five original short profiles, then overwrites the cached
pool with full prefill and requires a miss/rebuild. The three-token suffix plan
is selected in Rust before Engine reserve, so captured p3-only profiles can be
admitted without the backend making a cache/admission decision.

Serve handoff: the pushed HTTP gateway still requires
`len(prompts) == capacity`. Core's continuous gate deliberately uses the existing
TCP object interface, where independent arrivals are admitted. Serve must allow
individual HTTP arrivals and consume this object adapter before HTTP continuous
batching can be claimed. The current bounded prefix entries also do not replace
SGLang's multi-entry radix cache; additional captured prefix/suffix shapes and
backend storage are required for broader coverage. No launch optimization or
kernel change is included in this core patch.


## f022653 integration and acceptance correction

The core builder now calls serve's pushed `optimize.py`: cached QMD/CB0 plans
in VRAM, one root submission, no WFI, and its existing metadata-copy kernels.
Prefill output rows stay tied to object owners and use the same device-metadata
accessor as decode. Core does not maintain a separate submitter.

The original continuous gate failed: a new Request's one-second TTFT deadline
never outranked an older decoder's rolling 50-ms deadline. Rust now alternates
eligible prefill/decode phases at fenced boundaries for batched engines, retaining
deadline/round-robin ordering within each phase. The corrected B4 TCP gate passes
196 exact emitted tokens, including cancellation; 6/6 Requests retire, peak live
4, zero final Request arenas/user tasks. Five newcomers start while the original
128/128 Request is decoding, with observed TTFT 6.4--11.1 ms. This is service
parity, not an OS performance claim. The first prefix gate never ran because
the old driver stopped on the failed continuous gate; the replacement controller
runs the acceptances independently and queues only one GPU guest at a time.

Cold control correction: QEMU's host-forward TCP handshake can succeed before
the guest service starts. Readiness now requires a complete object-stats reply.
The first successful Linux observation (16.784 s VM-to-token, 0.421 s restart)
included a Python measurement parent, so it is not the tuned no-Python control.
`cold-launch.c` replaces that parent for the C server, locks and mincore-checks
the raw image, starts two fresh CPU-pinned processes/contexts and records both
timed boundaries. Its CUDA VMM capability query runs only after both timed
tokens. SGLang's measurement parent no longer scans package metadata before
launch. Raw logs remain outside Git; the qualified cold comparison is pending.


Accepted f022653 feature results: B4 continuous TCP emits **196/196** correct
tokens including a fenced cancellation, releases **6/6** Requests, peak live
4. B1 prefix gate emits **640/640**, releases **8/8**, records **4 hits / 12
skipped tokens** and two publications (the second follows full-prefill
invalidation). Thus **836/836** emitted tokens and **14/14** retirements pass
through the objects on serve's cached VRAM launch path. The service still has
the documented prefix/shape coverage limits and HTTP gateway handoff.

The eligible no-Python C-parent cold control reaches the first correct token
in **10.918 s**, versus prior ModelOS **7.846 s** (1.39x, one observation each).
Linux fresh-context warm restart takes **0.405 s**; its process-spawn intervals
are 0.985/0.319 s. The parent verifies **291073/291073** raw-weight pages resident
before each launch and mlocks them across both contexts. Both guest types now
use the C measurement parent; SGLang alone runs its required Python server.
Only the service children are CPU-pinned for the minimal C control. SGLang
retains all four vCPUs. CUDA VMM diagnostics occur after both timed tokens:
stock driver reports support with minimum/recommended allocation granularity
**2097152/2097152 B**. Allocation granularity does not prove hardware PTE size.
The earlier Python-parent 16.784/0.421-s numbers are superseded.

Q59 follow-up boundaries: l2's 129 live PTEs describe its Linux-DMA-owned GSP
queue buffer, not a demonstrated weights/KV SM MMU mapping API. A page-size
claim still needs that ownership handoff and a same-engine stock CUDA VMM
control. The best existing Flash Linux mode already pins H2D sources and has
zero warm disk reads; NVMe-only bypass cannot remove those RAM-to-GPU copies
(1.000x warm-scene bound, not a new throughput trial). Expert-aware prefetch
remains bounded by the supplied 1.263x idle-fill ceiling and is available as a
user-space policy. No exclusive OS information or process-model impossibility
has been established there; do not port a Flash engine solely for this bound.


Below-Graph diagnostic (no new kernels):

```sh
bash serve/core/production-build.sh PRIVATE_ROOT QUALIFIED_BUNDLE launch-control
bash serve/core/run-short.sh launch --root PRIVATE_ROOT --skip-invalidate 0
bash serve/core/run-short.sh launch --root PRIVATE_ROOT --skip-invalidate 472
```

The control uses serve's unchanged cached VRAM plans and its HTTP/TCP token
gate/timers. The ablation clears only QMD v05 bit 472 (texture-header invalidate)
on dependent decode nodes; the root remains unchanged. Kernel bytes and graph
edges are identical. These GPU trials are pending, not a below-Graph result.
Serve's existing constant-cache trials already showed no useful improvement,
so this controller does not queue a duplicate. Every job releases gpu.lock;
the single controller queues one guest at a time and yields to serve/kernels.

The first decode Request also brackets a retained-RM PMUMON clock query
(SDK control 0x20801037). It records timestamped programmed DRAM/GPC kHz during
decode, not an effective-clock counter; unsupported/empty samples remain a
measurement blocker. Subsequent timed Requests do not query RM. The generated
native C objects/link compile; only actual GPU completion can qualify the knob
and clock samples. A positive result still needs the same engine's tuned
stock CUDA Graph control at the same timing boundary and clock state.

The first SGLang cold guest could not form its internal TCPStore because the
minimal init brought up eth0 but left loopback down. That failed startup has no
eligible timing. Cold init now brings up lo, matching the existing stock perf
guest; both SGLang profiles are requeued through the same single-job controller.

## Runtime Steps and model-object moves (plan v3, quote 101)

`src/step.rs` is the allocation-free shared contract. Each round the owner
chooses its batch, chunking, routing, current placement and device roles.
`Step::new` copies an already built round; `Step::open`, `append` and `seal`
allow Ops to be discovered after a routing completion. N bounds storage, not
policy or graph shape. The owner polls each device once, routes completions by
Step ticket, and calls `post_ready`. It retains object leases until the Step
drains. Cancellation stops unposted work and drains accepted Ops; uncertain
ownership quarantines the affected Steps and both move placements.

GPU segments, CPU row ranges, model-object moves and network frames share
`Device::post/poll`. `Op::Move` borrows a non-Copy `memory::Move` reserved in
the owner's `ObjectMemory`. Drop the fenced Step before committing/aborting
the plan in that same table. Commit waits for data-copy AND GPU mapping/TLB
fences, not merely one DMA event. The owner resolves bindings from the current
Instance; the Image only supplies initial state.

`src/worker.rs` supplies a static SPSC CPU descriptor ring. `CpuDevice` is its
owner side; a dedicated `Worker` spins and invokes `CpuKernels`, the adapter to
existing production row kernels. Slots stay occupied through owner consumption
of the completion. There is no kthread, allocator or per-job FPU operation in
this path. `enable_role_fpu` is a privileged, one-time x86 role bootstrap for
AVX2/FMA/F16C, not a task-state save/restore. The role bootstrap must install
exception handling and transfer exclusive core ownership before calling it.

`src/disk.rs` currently implements disk-to-RAM object moves via an exclusive
byte-addressed polled `BlockQueue`. It splits large objects into bounded reads
and yields between polls. The role backend uses private bounce staging for
unaligned rows, writing no sector padding beyond the admitted object. Other
tier pairs require their CPU/DMA backend; no disk-write support is claimed.
The backend never publishes placement: the owner commits after the whole Step.

| Diagnostic milestone | Gate |
| --- | --- |
| CPU unit gate: graph joins, backpressure, cancellation/failure fences, CPU ring wrap, object moves and data-dependent graph growth | 27/27; no GPU, TCP, precision or token gate |
| Native M5 128/128 C1 pair, IQ3_S/IQ4_NL, 32768 MiB, shared 20-vCPU offload guest, same exact gate | Pending; current-path control recorded in docs/osdi/strata.md |

The existing Strata token flow still uses its legacy coordinator/pool until
these devices and segmented GPU completion are wired into the native owner.
No M5 performance or conformance claim follows from the unit gate.


## M5 activation and CPU role components

`Instance::retain` parks a drained Instance while keeping its allocation and
channel reservations. `begin_restore` binds an empty-batch activation Step;
`poll_restore` admits requests only after that exact Step completes. Cancelled
or fenced failures return to retained; an uncertain DMA quarantines the
Instance. This is not memory eviction or multi-model activation parity yet.

The `role-block` feature binds `DiskDevice` to the fixed-role virtio reader's
nonblocking post/poll interface. Each accepted disk read retains its cookie,
DMA buffer and descriptor until the used-ring fence. The boot header reader
uses the same queue synchronously before the owner starts. `CpuPool` presents
a set of existing fixed-core descriptor rings as one CPU device; production
row kernels remain the worker's callback.

`role-step-job.py --root /workspaces/build/core-step/role-activation
--end-marker /workspaces/build/core-strata/jobs/role-activation.done` builds
an isolated role kernel at the shared source pin and runs the shared launcher's
CPU-only functional profile. Payload loading goes through a real Rust
activation Step and polled virtio-blk; the existing Image CRC and HTTP/tokenizer
fixture gate follow. It requires the M4 fixture build (`--base`), source tree
(`--linux`) and build tools on the PVC. This diagnostic neither performs model
computation nor measures NVMe bandwidth. No GPU is used.

The per-token GPU/expert flow still uses the earlier native path. Its migration
to fixed CPU roles and Step dependencies remains M5 work; the activation
fixture is not a completed offload result.


The optional `--ple-source <source-capture>` component gate uses a generated
activation graph with a CPU Op dependent on all payload move Ops. Its fixed AP
consumes a descriptor ring, with the FPU enabled once at role entry; the linked
Strata IQ4_NL decoder produces one real token's PLE rows. Expected bytes come
from that source engine's recording and also match the production decoder on
Linux. Source input and output assets remain outside Git. The fixture AP then
returns to the role mailbox; ordinary production workers continue polling.
The current M4 runtime's role changes, object moves, idle and NMI checks remain
in force. This is a component diagnostic, not full offload execution: the HTTP
responses still use the checked token fixture, with no model computation or GPU.


`--expert-source <source-capture>` links the existing production dispatcher and
row kernels. Its coordinator posts each production row phase as a child Step
through `CpuPool` descriptor rings. The component checks CPU contributions
against the same production objects on Linux; resident GPU expert rows remain
zero CPU contributions, not LLM outputs. Its two worker roles are a component
allocation, not a policy requiring a fixed core count. Load-driven role and
placement changes across full inference requests remain M5 work.

`mos_core_role_moves_post` accepts opaque pointers to the owner's live
`memory::Move` plans. The older disk-manifest functions are boot-only adapters:
M4 delegates validated payload subranges, the adapter imports initial disk
objects into a bounded placement table, and activation commits after its whole
Step fence. This delegated component table is not yet unified with the full
serving Instance's memory owner. No per-token offload or multi-model completion
is claimed by these component gates.


The expert component now uses real M4 mailbox role changes between production
row phases. The owner selects participation from the current routed row count;
child Steps drain before roles return to idle. The queue capacity remains a
bound, not a permanent assignment. Request-boundary tensor moves also use the
CPU Move backend and may run on different physical cores after mailbox fences.
`CpuKernels::move_object` binds that backend to the existing freestanding memcpy.

For this diagnostic, `role-expert-fixture.py` builds a private overlay of the
current M4 runtime exposing its existing pending Move as an opaque pointer.
The original `ObjectMemory` reserves the source and destination, the core Step
copies data, then the original runtime verifies, commits and frees. No second
memory owner is introduced for these runtime moves. This build overlay neither
edits the trim lane's source nor replaces the full offload owner integration.


`strata-dispatch-role.c/.h` is the reusable process-free binding for the
production host dispatcher. An Instance supplies its admitted memory services,
clock and acknowledged core-role transitions. `start/run/stop` retain the same
production routing, quantizers, row planner and optional captured GPU-plan
callbacks as the earlier adapter. Every row phase uses child CPU Steps; the
owner may select different workers from current phase size and availability.
Uncertain child ownership traps through the Instance's fatal handler, retaining
cores and targets. Dispatcher metadata is destroyed only after its phases drain.
The native component now exercises this binding, rather than separate fixture
scheduling code. Binding it to the full offload GPU program remains outstanding.
