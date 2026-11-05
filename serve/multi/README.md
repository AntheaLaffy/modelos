# Two Images on one RTX 5090


Plan v3 handoff (coordinator, 2026-11-05): this lane has stopped after its
current jobs. No additional job is queued. Work resumes after M5 on core's
Step engine; activation/lifetime integration belongs there. The older work
order and "next" paragraphs below are historical diagnostics, not permission
to resume the separate multi-model runner. No final evaluation or isolated
OS-gain claim is made.

| Closed milestone | Result | Boundary |
|---|---|---|
| Parked Image payload capacity | 40 copies; 40/40 exact reactivations; 30755786720 payload B | 32 GiB shared-launcher guest; 20 Qwen + 20 Smol copies; two fixed GPU execution slots; native captured-prefix decode, context256/.20; no text/prefill/HTTP |
| Incremental parked Image resources | 32 B explicit record plus payload/page overhead; no new process or GPU context | Fixed RM heap use 3610443776 B; total host idle CPU .093 cores at zero copies, .117 at 40; not a per-model CPU estimate |
| Already-queued pinned-H2D preparation | Incomplete; no RAM activation time | Qwen reached prompt-a's eight output tokens, then capture timed out in prompt-b; no qualified H2D Image pair or latency ratio |

The successful capacity result is retained in
`/workspaces/multi/image-parked/result.json`; Linux parked resource/capacity
rows are in `/workspaces/multi/parked/result.json`. The unfinished H2D capture
is `/workspaces/multi/20261105T072225Z-image`, with status in
`/workspaces/multi/ram-dma-capture/result.json`. Its guest exited and GPU vendor
remained 0x10de. This is a capture-timeout blocker, not an activation latency
or GPU speed result. Both this lane's bounded local-disk trial files have
already been removed. Existing artifacts remain under this lane for the M5
handoff; no per-run logs or binary payloads are committed.


Plan v2 (`docs/osdi/plan.md`, coordinator-owned) now governs setup, boundary,
baselines and order. All numbers below are historical diagnostics, not final
results: the shared `hw` launcher, tap, pinning/quiet-host setup and the
20-sample activation run are pending. Work order is matched HTTP activation, idle cost/capacity at 32 GiB
RAM/VRAM, RAM DMA, retained/restoring Instance states, Qwen3-8B, then the mixed trace.
The current SGLang activation diagnostic uses eight vCPUs/32 GiB and the
frozen 8192 context, .85 memory fraction, 128 maximum requests, 128/1 text
HTTP/SSE shape. It parks A through the engine's existing memory-saver API;
parking time is included. It is not a final launcher result.
The SGLang HTTP disk-control milestone now passes three exact token/text
checks, including checking A after resuming. Parked A uses the production
`--enable-weights-cpu-backup` option: without it, SGLang discards its weights.

| Running-system activation diagnostic, 128/1 text HTTP/SSE | Median ms | Local disk bytes per activation |
|---|---:|---:|
| SGLang fresh Qwen process/context while Smol A is parked | 20869.599 | 1192366080 |

Three samples, guest loopback TCP including server tokenizer/detokenizer,
fresh prefill and complete one-token stream; exact against B's original
worker. Median components are A parking 69.273 ms, process-to-ready
20659.362 ms, ready-to-first-token 136.492 ms. Inside process setup, production
weight load is 512.489 ms and decode graph setup 1483.199 ms; these are nested
components, not additive with process-to-ready. Logical model parameter size
is 1192099840 bytes. Most setup remains Python/engine initialization; no
independent disk-versus-DMA attribution is claimed. The one local file is
removed after the job. These are diagnostics, with no ratio to the unequal
native captured-prefix result. vLLM disk controls are recorded below.

The vLLM disk milestone also passes all six exact token/text checks. A is
SmolLM with a level-1 backup; B is Qwen, either parked at level 2 with its
production `reload_weights` API or created in a new process/context. Both
start while A is serving, include parking A, and retain the guest/RM.

| vLLM running-system disk diagnostic, 128/1 text HTTP/SSE | Median ms | Disk bytes |
|---|---:|---:|
| Level 2 wake + production disk reload | 617.008 | 1503301632 |
| Fresh process/context/engine | 25797.170 | 1503301632 |

Three samples per row, guest loopback TCP including server tokenizer,
detokenizer and fresh prefill. Level-2 median components: park A 23.280 ms,
wake weights 52.936 ms, reload 527.465 ms, wake KV 4.675 ms, request to first
token 9.623 ms. Logical model parameters total 1192099840 B; disk sectors and
parameter sizes are not PCIe telemetry. Separately computed medians need not
sum. Best measured Linux disk diagnostic so far is vLLM level 2; no matched
ModelOS HTTP ratio exists. CUDA/CRIU into the same running guest is next. Its first attempt did not boot:
serve's orphan QEMU held VFIO after its lock owner exited (vendor stayed
0x10de). It was left untouched and exited before the retry. The retry adopts
`serve/eval/guest.py` for CPU pinning, tap/vhost and disk flags. Since that
launcher's timing disk is read-only, public checkpoint creation is an untimed
preparation on this lane's network volume; the next restore job will stage it
into one bounded local raw file. No CRIU activation time exists yet. The first shared-launcher dump reached
three valid original-worker requests, then public CRIU rejected its established
TCP sockets because the guest lacked `iptables`. The retry supplies Debian's
unmodified iptables/nft backend and libraries under this lane's toolchain,
only to the private guest; no host firewall is modified.
The public dump now passes and contains 13768638294 bytes. This is untimed
preparation, not activation latency. `criu-restore.py` stages a dump into one
bounded local raw image, then uses the shared launcher in a guest already
serving A. The host client uses direct tap TCP on CPUs20-23; activation-control
file polling stays in the diagnostic total and is reported as a residual.
The prior dump listened on loopback, so this job recaptures once with the
original server bound to all guest NICs. No port-forwarding proxy is added.
The first already-running-guest CUDA/CRIU restore reaches an exact host tap/TCP
first token in 6122.338 ms (one sample): A parking 63.352 ms, public restore
6028.769 ms, file-control residual 10.258 ms, HTTP request to first token
19.958 ms. It reads 5067345920 virtio disk bytes from a 13767173271-byte
logical checkpoint (sparse backing); boot, RM, dump and staging are excluded.
This is diagnostic, not a median or a matched ModelOS ratio. The second
restore was rejected because the first request appended to the captured
external stdout file. The retry resets only its captured length outside
timing; no model weights, token gate or checkpoint payload is changed.

Both production Images restore at their original GPU VAs in separate GPU
address spaces. All 30 ModelOS first-token samples (24 resident, six RAM) and all 24
Linux resident checks pass.
The resident result is negative for the 10x hypothesis: Linux worker-local
medians are 1.345500 ms (Qwen) and 0.707256 ms (SmolLM), versus ModelOS
1.338124 / 0.685285 ms, only 1.006x / 1.032x. This comparison excludes
prefill, tokenization and TCP; Linux dispatch medians including Unix IPC are
1.643922 / 0.971993 ms. CUDA Graph and the production sampler come from the
original SGLang workers; copied-input/control bytes differ, and exact cubin
hash identity has not been independently established. No causal OS gain is
claimed. The vLLM sleep secondary baseline also passed. The earlier stop on resident switching is withdrawn. Resident parity does
not decide disk/RAM activation. Work resumes with live-system disk activation,
then bulk DMA and matched Linux RAM controls; stop only if both activation
tiers are below 1.2x against the best matched Linux control.


The first live-system local-disk diagnostic passes one exact B token and
checks A again afterward. A is SmolLM, B is Qwen, RM stays live and there is
no reboot. Total is 502.512 ms: staging allocation 120.043, direct disk read
251.844, VA creation 2.899, memory resources/maps 19.868, BAR transfer 70.192,
copied setup 7.114 and first native decode 1.373 ms; residual is included in
total. It reads 1,247,481,856 bytes, issues 1,247,440,374 copy bytes and only
2,195,456 small-state zero bytes. The one local-tier image was removed.
This is an internal captured-prefix BAR diagnostic, excluding full prefill,
tokenization and HTTP, not DMA acceptance or an OS-speedup claim. The
same-running-guest Linux fresh-B HTTP control has now passed; pinned-weight reload remains pending;
no matched ratio exists yet.

The pair is Qwen3-0.6B BF16 and HuggingFaceTB/SmolLM2-135M BF16
(`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`). Both models have run through the original SGLang workers in the stock
guest, Image capture, and paired ModelOS restore.
Qwen uses hidden 1024 / 28 layers / 8 KV heads; SmolLM uses 576 / 30 / 3.
Their safetensors files total 1,503,300,328 and 269,060,552 bytes respectively;
these are file sizes, not measured GPU transfer counts.

| Internal first native decode token after stock prefill snapshot | Median ms | Copy bytes | Zero bytes | MMIO store bytes | Linux control |
|---|---:|---:|---:|---:|---|
| Qwen3-0.6B / resident | 1.338124 | 110886 | 0 | 32 | 1.345500 ms / 4938 API-copy B |
| Qwen3-0.6B / ram-retained-allocation | 205.215346 | 1247220006 | 2510278656 | 32 | Not measured before stop |
| SmolLM2-135M / resident | 0.685285 | 61650 | 0 | 24 | 0.707256 ms / 4938 API-copy B |
| SmolLM2-135M / ram-retained-allocation | 98.071316 | 290058450 | 1275056128 | 24 | Not measured before stop |

Timing includes captured input reset and sampling, excludes prefill,
tokenization and TCP. Resident cases have no weight copies. RAM cases empty
nonqueue state outside timing, retain physical allocations/VA reservations,
and time the existing snapshot zero/copy restore plus first token. These are
rematerialization results, not allocation eviction or disk activation. Byte
counts are software-issued copy/zero/MMIO sizes, not measured PCIe traffic;
RAM zero timing also contains the existing restore's serial progress logs.
Linux resident control passed; Linux RAM and matched
ModelOS HTTP/SSE remain unmeasured; the local-disk diagnostics above differ in boundary. The vLLM secondary baseline includes
text tokenization, TCP and fresh prefill; its totals must not be divided by
the ModelOS snapshot-decode timings.

The secondary vLLM result has a different boundary: HTTP/SSE on loopback TCP,
text tokenization and a fresh 65-token prefill, one output token, three
samples per row. Sleep is level 1; CPU-backup bytes are counted by its
allocator. Resident request-path bytes were not measured. Wake accounting
writes a small local measurement file before returning the HTTP response;
its cost is included in the HTTP wake/first-token totals. These figures do
not establish a matched ModelOS HTTP or RAM speedup.

| vLLM / model | Resident HTTP first token ms | RAM wake HTTP ms | RAM wake to HTTP first token ms | CPU backup copied to GPU B |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 10.913834 | 37.190678 | 45.176101 | 1266679808 |
| SmolLM2-135M | 10.581208 | 14.367658 | 23.414316 | 291504128 |

Preparation and capture use the existing `modelos image build`, with its
mutable paths redirected into `/workspaces/multi`. The private compiler copy
retains the original production capture and native restore implementations.
It reads the installed bootstrap source/build assets; it does not modify
`/workspaces/kernels`, `/workspaces/serve/current-image`, or other lane outputs.
The image compiler source revision is recorded outside Git. The milestone job uses one outer GPU lock and removes nested lock
acquisitions from its private compiler copy.

```sh
cd /workspaces/worktrees/multi
cp serve/multi/run-job.sh /workspaces/multi/run-job.sh
chmod +x /workspaces/multi/run-job.sh
# Choose one milestone only; remove the preceding RESUME before submitting it.
rm -f /workspaces/multi/RESUME
setsid nohup flock /workspaces/gpu.lock /workspaces/multi/run-job.sh serve/multi/job.py > /workspaces/multi/job.log 2>&1 </dev/null &
# Other milestones, submitted individually, are linux-pair.py and vllm-sleep.py.
```

The milestone runner is `serve/multi/job.py`, started by
`/workspaces/multi/run-job.sh` under one outer `flock`. Its 29-minute timer
starts after acquiring the lock. It writes the exit code to
`/workspaces/multi/RESUME` at the end, success or failure. ModelOS internal
resident-switch and RAM-rematerialization measurements come first; RAM
measurements retain allocation reservations and are labelled accordingly.
The earlier stop is withdrawn. True allocation-eviction activation, matched
Linux RAM/disk controls, bulk DMA and paired ModelOS HTTP/SSE are in progress.
Aegaeon and Prism are cited only per plan v2. Each disk job removes its dedicated local-tier file.
These internal measurements reject a 10x resident-switch improvement; they
do not complete a matched end-to-end serving comparison.


The live-guest public CUDA/CRIU row now passes all three host tap/TCP token
and text gates. Already serving A, local disk B activation to first token:

| Shared-launcher diagnostic, 128/1 text HTTP/SSE | Median ms [min-max] | Disk B, median |
|---|---:|---:|
| CUDA/CRIU restore into running guest | 5631.735 [5572.723-6280.734] | 5067243520 |

Boot, RM, checkpoint creation and staging are excluded; A parking and the
file-control residual are included. Logical snapshot size is 13767173271 B;
its sparse ext4 representation has fewer read sectors. No matched ModelOS
HTTP ratio exists. These three non-quiet-host samples remain diagnostic.

The next milestone, `parked.py`, records SGLang memory-saver CPU backups and
vLLM sleep levels 1/2. It adds independent alternating Qwen/Smol engine
replicas until admission or exact reactivation fails, with no count inferred
from one model. Guest RSS/PSS, processes, NVML CUDA-owning processes/VRAM and
five-second idle CPU are recorded alongside actual host QEMU RAM/CPU. Host
QEMU RSS includes guest pages touched during prior activation, even when
those guest pages are later free, so it is not called per-model live memory.
These are resource-capacity checks, not distinct pretrained identities or
models held at an SLO. ModelOS Image retention/capacity is the following
milestone, before RAM DMA and Instance lifecycle integration per plan row 5.


Parked Linux diagnostic: shared launcher, 32 GiB guest, alternating independent
Qwen/Smol replicas. Each admitted prefix reactivates every model and passes its
own original-worker 128/1 HTTP token/text gate. All three variants reached six
parked engines. SGLang failed the seventh-prefix reactivation with a guest RAM
OOM killing its first scheduler; vLLM levels 1/2 refused the seventh admission
because free VRAM fell below the frozen .85 startup requirement. This is a
configuration-dependent lifetime limit, not 32 GiB of model weights or an SLO
capacity; no ModelOS capacity ratio is claimed.

| Parked diagnostic at 6 engines, median per model | Qwen RSS/PSS GiB | Smol RSS/PSS GiB | VRAM Qwen/Smol MiB | Idle CPU cores Qwen/Smol | Processes per model |
|---|---:|---:|---:|---:|---:|
| sglang | 6.418/5.101 | 5.010/3.692 | 854.0/852.0 | 1.024/1.024 | 4 |
| vllm1 | 6.148/5.154 | 4.208/3.213 | 778.0/776.0 | 0.014/0.016 | 3 |
| vllm2 | 4.166/3.172 | 3.778/2.782 | 778.0/776.0 | 0.016/0.014 | 3 |

CPU is a five-second idle observation. These SGLang flags retain its default
idle loop; the CPU cost is engine policy, not an isolated OS cost. Each engine
keeps one NVML-observed CUDA-owning process (exact context counts are not
exported). Host QEMU RSS is 32.26 GiB for every variant, already present at
baseline because the VFIO guest memory is resident; its idle CPU at six models
is 6.072 cores for SGLang and .314 for both vLLM levels. Guest PSS, not summed
RSS or host-envelope deltas, apportions shared library pages among engines.
The next Image milestone retains independent opaque payload copies and
activates them through two fixed production restore slots. Its native
captured-prefix gate is weaker than the Linux text HTTP gate and is explicitly
a diagnostic until the matched service path and Instance lifecycle exist.


The native Image retention milestone passes all 40 capacity reactivations.
A 32 GiB shared-launcher guest admits 40 alternating independent Qwen/Smol
payload copies (20 each), 30755786720 payload bytes plus 1280 bytes of explicit
Image records. The next Qwen allocation fails with 679768064 guest bytes still
available. Qwen/Smol payloads are 1247481590 / 290307746 bytes. Their two fixed
GPU execution slots use 3610443776 RM heap bytes throughout; adding parked
payloads changes no RM heap allocation, user process or GPU context count.
Host QEMU idle CPU is .093 cores at baseline and .117 with 40 copies, and host
RSS is 33.57 GiB including the fixed VFIO envelope and two loader fixtures.
This is native captured-prefix decode with the old context256/.20 captures,
not full text HTTP or 40 distinct pretrained models; the original loader
payloads remain extra fixed overhead. Do not divide this count by Linux's six
HTTP-qualified engines or attribute the difference solely to the OS.

Next is RAM DMA: the qualified service DMA path is output readback, not bulk
weight H2D. `ram-dma-capture.py` asks the existing Image tool to capture CUDA's
production pinned Tensor.copy_ graph before the unchanged model graph, for
both models under frozen context8192/.85/max128. Copy packets and dependencies
come from CUDA; no kernel or CE packet is hand-written. This capture/build job
has no activation-time result; retained-allocation RAM timing and the matched
HTTP boundary follow after the artifact gate.
