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
CARGO_TARGET_DIR=/tmp/modelos-core cargo test --manifest-path serve/core/Cargo.toml
```

The CPU engine is a deterministic contract fixture, not a model or performance
baseline. Retain/restore, training Jobs/Tasks, device-reset
recovery and adversarial isolation are not implemented. No C1/C2 acceptance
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


## Flash-Next transfer handoff

The existing resident scene enters `/tmp/modelos-perf/llama/llama-b12032/llama-server`
through `serve/perf/residentbench.py`. Its GPU library links libcuda, libcudart
and cuBLAS. There is no native GGUF/routed-expert Engine in the current core or
production-engine lane; the current image/layout ABI is Qwen3-0.6B. Consequently
there is no identical Flash-Next Engine on the ModelOS side to time. Do not
substitute a Qwen copy microbenchmark or CPU plan count for this experiment.

The required handoff is an admitted Flash engine plus immutable extent
capabilities (image/generation, tensor/expert ID, source/destination tier,
offset/length/alignment), completion fences and an invalidation/reset epoch.
Core can then merge copies only when both physical runs are contiguous and
have compatible owners/generations/fences, and share a pending immutable copy
among its referencing Requests. The engine must expose this metadata before
copying, rather than asking core to infer tensor identity from opaque CUDA
pointers. Those identities, resident layers, expert-cache policy and buffer
lifetimes already exist in the Linux server. The Linux control must receive
the same plan API. No OS-only information or inability of a process server
has been established for this candidate. Native execution and the transfer
handoff are the blocker, not evidence of a placement gain.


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
