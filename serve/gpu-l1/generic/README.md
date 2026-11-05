# Production image TCP adapter

Qwen3-0.6B BF16 uses the accepted SGLang 0.5.23 kernels and mega tuning from
`serve/kernels`. Linux SGLang is the comparison, not a second service engine.
This adapter retains prefill and decode programs in one captured GPU address
space. It uses the generic image compiler and restore runtime;
GPU instructions, QMDs, parameter blocks and dependencies remain opaque.
Only named integer input/attention tensors and sampled output slots are typed.

The reference guest requires the ordinary CUDA stack. The ModelOS guest has
no CUDA userspace, libcuda, init or initramfs. Core Rust Image/Instance/Request
objects own admission, scheduling and lifetime. Stable per-request KV rows
are shared across the captured graph buckets; a newcomer never causes a
resident's prefill to run again. Unsupported shapes fail admission.

On the Workspace, with at most one GPU job queued:

```sh
PATH="$PWD/serve/kernels:$PATH" modelos image build --engine sglang \
  --model /workspaces/models/qwen3-0.6b/hf --batch 4 --config CONFIG \
  --serve --reference QUALIFIED_CAPTURE/reference.json --output IMAGE
/workspaces/venvs/perf-sglang/bin/python serve/kernels/modelos image run IMAGE
```

`CONFIG` is the kernels lane's accepted command/requests directory, including
its tuning environment. Optional `family_cases` in requests.json adds input shapes to the image. The builder
gets full references from the original worker before compiling prefill. The family
records paired prefill/decode programs;
it must not concatenate independent snapshots with different VA/KV layouts.
Use `--fresh-reference` when changing the bucket or KV configuration: it warms
each shape and obtains full outputs from the unmodified worker before capture.
The resulting `reference-cache.json` can be supplied with `--reference` while
keeping `--fresh-reference` on a retry of that same profile. A cache from
another profile is regenerated before it can qualify the image.
Images and traces remain in `/workspaces/serve`, never in Git. The existing
SGLang HTTP/SSE client talks through the external framing gateway and the
in-guest TCP service; every timed output is checked. Image restoration is a
cold cost and is excluded from warm request throughput.

`--batch` on image run selects a captured reference batch. `--batches 1 4`
measures several batches in one guest. Building with `--benchmark-batches 1 4`
keeps capture, binding and the first TCP measurements under one GPU reservation.
`--shape ledger` measures 128/128 plus 64/1, 512/1 and 1024/1 at B1; larger
batches use 128/128. The image must contain those captured input shapes. `--gate-shape` on the
low-level production runner scopes qualification to exactly the requested shape;
its reported token count must not be described as the full image gate. Prefix
cache and chunked prefill are not yet implemented by this image adapter.

The composed provider is control-only (`production/run.py --composed-control`).
The native build tree is a shared cache; image run uses the image's frozen
`bzImage` and `memory.bin`.

## Shared text HTTP boundary and Linux control

`text-corpus.py` samples the production ShareGPT dataset into text prompts whose actual tokenizer output has exactly
the requested length. `stock-http.py --corpus CORPUS --output STOCK_RUN` measures
stock SGLang and writes its full token/text references. Its caller holds
`flock /workspaces/gpu.lock`. Use the same corpus with `--config CONFIG` for
the captured engine's independent original-worker oracle (`TUNED_RUN`). BF16
kernel choices can change tokens; each engine must pass its own oracle, with
the same texts and lengths. The production runner's `--text-reference
TUNED_RUN/reference.json` sends those texts through a loaded tokenizer and
SGLang's production incremental batch detokenizer in the gateway. Both systems
use `one_batch_server`; the shared client adapter changes only its outgoing ID
envelope to text after its latency timer starts. Timed token IDs and final text
are checked after that timer stops. Tokenizer initialization and cold restore
are outside the warm request boundary.

For the OS control, add `--linux-image NEW_IMAGE --config CONFIG
--reference-cache CACHE --text-reference TUNED_RUN/reference.json` to
`stock-http.py`. The compiler retains clones of the original CUDA model graphs
and captures the existing production sampler. CUDA joins these child graphs;
no GPU kernel or argument ABI is written by hand. The same live recording builds
`NEW_IMAGE`, so the native image and Linux control share their kernel code and
the generated Rust Image/Instance/Request core. Linux uses one CUDA graph launch
per forward, a pinned CPU and busy polling. It also reuses stock-driver BAR aliases
retained by the recorder. It measures pinned CUDA copies, BAR inputs with CUDA
output copies, and BAR inputs and outputs, keeping the fastest qualified mode
per shape. These mappings work in Linux userspace; removing CUDA copy calls is
not itself an OS result.
The original Python scheduler sleeps throughout its measured TCP service.

Before that control starts, the recorder closes its trace, restores original
mapping protections and signal handlers, and bypasses observation. Its optional
dirty-page mode accelerates compiler observations of CPU-written BAR pages;
full checkpoints still record GPU memory. The Linux server is a build-time
shared library inside the compiler worker so the original GPU allocations and
graphs stay alive. Python does not execute requests on the control's hot path.
Run `NEW_IMAGE` separately with the same `--text-reference`, batches and shapes
to obtain the OS pair; neither the stock comparison nor a decode-only image
number substitutes for that pair.

Build with `modelos image build --serve --text-reference TUNED_RUN/reference.json`
to bind that oracle and make the shared text boundary the image-run default.
Rebuilding the CPU runtime preserves this binding.

New images collect one accounting request after each required throughput profile;
it does not enter the three-run throughput median. CPU counters cover copies,
submission, the Rust calls, guest TCP and the complete gateway event-loop thread.
Tokenizer and production detokenizer CPU time are reported separately. Native
GPU spans use the existing USERMODE timer and observed completion timestamp;
incompatible timestamps remain unavailable. Linux uses CUDA events around its
joined production graph. NET_RX/NET_TX time uses one optional counter at existing
softirq boundaries on ModelOS and the stock tracepoint timestamps on Linux.
Components can overlap: do not sum them as a serial request-latency partition.

`stock-http.py --account-reference STOCK_RUN/reference.json --corpus CORPUS
--output ACCOUNT_RUN` collects the stock service components. CUDA events on SGLang's existing forward stream measure GPU spans; thread CPU
timers cover active scheduler/admission calls. Optional CUPTI counters time
CPU driver launch/copy/synchronization APIs and collect scalar DMA intervals;
missing activity timestamps remain unavailable. No activity trace is written. The same five
text profiles and strict token/text gates apply. Counter files, traces and
compiler caches stay under `/workspaces`; none belongs in Git.

`modelos image run IMAGE --owner-tcp` selects the experimental CPL-0 TCP owner:
accept/receive, Rust admission, recorded graph submission and response send run
on the same core, without a receiver-kthread handoff. It drains pending accepts
before GPU progress and shuts down the read side before retiring a socket.
The threaded transport remains the default; this switch changes no GPU payload
or graph, and must be measured against the same-kernel Linux control.

## DMA and common-clock milestone

The accounting table now includes the qualified Rust/Linux control as M / L / S.
The old M and L GPU spans have different endpoints. New accounting version 3
uses the same retained BAR0 USERMODE clock around the complete backend call on
both systems, including publication, graph gaps and completion polling, before
CPU output consumption. Linux falls back to version 2 CUDA events if its stock
mapping cannot expose that timer; the job marker reports this explicitly.
These spans overlap launch CPU time and are not pure arithmetic durations.

A builder fixture can set `family_output_dma: true`. CUDA captures the existing
production sampler plus `Tensor.copy_(..., non_blocking=True)` into pinned host
memory. ModelOS restores the observed graph, allocations and original GPU VAs;
its CPU consumes the host slot after recorded GPU completion. The matching
Linux service uses the very same sampler/readback graph and host slot. Builder
warmup publications are preserved in the raw recording and excluded from the
replay program. Unsupported copy-engine completion/setup formats must fail in
the generic tool rather than fall back to hand-built packets or BAR output.
The separate-publication DMA path passes the complete 29958-token text TCP
milestone. Its B64 output-read CPU is 0.0002 versus BAR's 0.0393 ms/step;
the service table records all shapes, including its slower prefill rows.
If its output gate fails, `enqueue.py submit --bar-readback-control
--reuse-built-image IMAGE` scopes the existing text TCP gate to 128/128 B1,
reading the sampled device slot on the exact same frozen image. It takes no
new recording or payload copy and distinguishes compute from DMA readback.
Inline QMD reduction releases also use paired checkpoint observations: their
payload is an operand, not necessarily the final GPU-written counter value.
The generic compiler preserves those packets, resets each counter once at the
program boundary and waits for its observed value at the final inline producer,
before a later copy-engine publication can restore CPU-written dependency state.
Indirect whole-graph contracts retain their phase-final wait. The first DMA TCP attempt exposed this missing sampler contract
before any token gate or throughput measurement completed.

The separate-publication resident path passes the full 29958-token text gate
and is the default for joined-graph images. `--launch-control original` retains
the full-reset control; grouped publication remains opt-in and unqualified.
Retained DMA recordings can also use `enqueue.py submit --reuse-capture CAPTURE
--linux-control RESULT` without `--launch-only`: the compiler rebuilds on CPU,
then the native DMA and BAR-read controls each acquire the shared GPU lock.
The marker explicitly distinguishes the reused Linux control from a fresh pair.

`enqueue.py submit --restore-policies --reuse-built-image IMAGE
--linux-control RESULT` rebuilds only CPU code and shares the payload and page
indices. Each existing full text TCP milestone holds `gpu.lock` separately.
The original restore is the native control. The opt-in policies request the
largest fully aligned legal GPU page (512 MiB or 2 MiB), reverse backing-object
allocation order, override VIDMEM PTE kind to pitch 0, request RM compression for
large (at least 64 MiB) backings, or use WFI preemption and a 100 ms TSG timeslice.
Original VAs and all captured GPU programs/packets remain unchanged. RM returns
and physical backing offsets are logged outside Git; returned attributes are
not hardware PTE readback. A rejected allocation or token gate rejects that
candidate and the job proceeds; vendor `0xffff` stops the job. These settings
are experiments, not OS wins or default service choices. Stock RM also exposes
several of these controls; a win still needs a Linux control tuned equivalently.

Queue it without waiting for the shared GPU:

```sh
python3 serve/gpu-l1/generic/enqueue.py submit --output /workspaces/serve/JOB \
  --config CONFIG --corpus TEXT_CORPUS --reference-cache WORKER_CACHE \
  --text-reference TUNED_ORACLE
```

The submitter freezes committed source, guards against another serve job, then
starts one `flock /workspaces/gpu.lock` job. It measures Linux and native DMA,
then the native BAR-read control with the same graph and pinned-host DMA still
present; this last comparison isolates CPU output consumption. Every run uses
the same SGLang text HTTP/SSE client, full shape matrix and strict worker/token/
text/lifetime gates. `JOB/done.json` is written on success or failure, with
per-shape tok/s pairs and whether a common GPU clock was available. The worker
never promotes an image. All job data stays on the PVC outside Git.

## Resident launch plans (pending GPU qualification)

The launch-only fixture sets `family_joined_graph: true` and leaves
`family_output_dma: false`. CUDA joins the existing model graph and production
sampler graph with its ordinary child-graph API, warms/uploads it, and records
the resulting whole forward. Linux instantiates that identical whole graph.
The compiler requires one observed publication; it does not concatenate
submissions or invent ordering packets. Kernels and their argument bytes remain
unchanged, at the recorded VAs. This measures launch changes with the original
output-copy strategy, independently of the DMA experiment.

A one-publication plan is copied once on activation, and copied again when the
batch/phase changes. Immutable command bytes stay resident. For each CPU-write
range the compiler compares the actual published bytes with both captures'
post-execution snapshots; differing eight-byte blocks remain reset patches.
Unknown snapshot coverage remains fully mutable. The runtime preserves the
existing GPU-counter ownership exclusions and completion checks. Typed request
inputs are written after plan activation, before publication.

Completion candidates in retained QMD pools must belong to the submitted
entry. Family compilation follows the original QMD-v5 dependency pointers
from captured shaderless or direct-schedule graph roots and keeps their
observed release fields, as well as releases from explicitly uploaded QMDs.
Scope follows the submitted entry version; counter values cover both worker
captures. It rejects an unsupported graph entry rather than
guessing which retained descriptor executes. This does not generate packets
or change QMDs, kernels, dependency links or runtime polling deadlines.

Observer-only host imports are identified by their recorded auxiliary ownership:
auxiliary 1 belongs to the checkpoint observer, while auxiliary 2 belongs to
builder preparation of production graphs. The observer's private DMA staging
must not become a per-token CPU-write replay. Its backing is retained for the
same-VA image; its spurious writes and QMD lookalikes are excluded from programs.
The following is an offline count from the accepted Qwen3-0.6B BF16 recording,
not a TCP timing or a new token gate:

| Decode bucket | Recorded CPU writes/step | After excluding observer staging |
|---|---:|---:|
| B1 | 304 KiB | 300 KiB |
| B4 | 2348 KiB | 300 KiB |
| B16 | 2348 KiB | 300 KiB |
| B64 | 2344 KiB | 296 KiB |

Use `enqueue.py submit --launch-only` with the same arguments as the DMA job
after that job has ended. This queues the same Linux/native text TCP milestone,
with the same strict token/text and lifetime gates; it omits the unrelated DMA
BAR-read ablation. No serving default changes before the GPU milestone. A job
already queued retains its frozen source, so CPU development cannot change it.

The generic completion observer also recognizes the captured CE four-word
semaphore: SET_SEMAPHORE_A/B/PAYLOAD followed by LAUNCH_DMA with system flush.
It reads the NVIDIA class-header fields and retains the actual command bytes;
unknown formats still stop compilation. This repairs the DMA compiler boundary,
not a kernel. Runtime qualification of the DMA path is still pending.

CUDA can publish several ordered entries for one whole graph. The resident
compiler now supports those actual boundaries instead of requiring exactly one
publication. Reset patches retain publication-specific versions. It groups
GP_PUT only when the recorded entries use one channel, command bytes survive
final materialization unchanged, counter initial states agree, and all remaining
write conflicts belong to known queue/counter/command ranges. Otherwise it
keeps CUDA's original publications and reports why grouping was rejected.
Original packets and their GPU dependencies are never rewritten.

Complete recorded pages remain the activation image. Producer-time byte-change
masks distinguish newly changed bytes from stale observer DMA bookkeeping;
publication-version conflicts and unknown snapshot coverage remain mutable.
This avoids turning checkpoint side effects into per-token reset work.

A retained capture can be rebuilt without recording another weight snapshot:
`enqueue.py submit --launch-only --reuse-capture CAPTURE_JOB --linux-control
QUALIFIED_LINUX_RESULT ...`. It reuses the exact recording and page indices,
builds on CPU before taking `gpu.lock`, then runs the full native text TCP gate.
The end marker explicitly says `linux_control_reused: true`; this is a comparison
with the existing qualified Linux measurements, not a fresh concurrent pair.
A new OS gain must still be confirmed against a fresh matched Linux control.

The first grouped whole-graph TCP trial failed its first 128-token B1 vector
(Qwen3-0.6B BF16, text HTTP/SSE with tokenizer/detokenizer); no throughput was
qualified. Grouping is therefore opt-in (`--launch-control grouped`), and the
original per-publication reset/fence path is the default. Byte compatibility
alone did not establish the required execution/completion ordering.

`enqueue.py submit --launch-only --launch-ablation --reuse-built-image IMAGE ...`
shares the immutable GPU payload and rebuilds only CPU code. It first runs the
existing B1 128/128 token/text gate with `--launch-control original`. If that
passes, it runs the full ledger matrix with `--launch-control resident`, retaining
all original publication boundaries. The ordinary lifetime/cancellation checks
remain in the milestone; this adds no new verification suite. Both success and
failure write the end marker. No serving image is promoted by this job.


For the direct text pair, add `--text-runtime QUALIFIED_CPU_RUNTIME` to the
existing queue command. The job snapshots its CPU object/shared library, builds
one fresh DMA image from the retained production kernels, and runs both systems
through the same text HTTP/SSE client. Native port 8000 and the compiler's Linux
port 8001 are explicitly forwarded; both preserve the Rust loopback TCP service.
The already-qualified BAR ablation is not repeated for this CPU-component pair.

`--pair-only --benchmark-batches 16 64 --benchmark-shape 128/128` queues a
fresh same-kernel Linux/native pair limited to those existing text profiles,
without the already-qualified BAR ablation. Capture still preserves the shared
production image and its worker references. Omitting `--text-runtime` retains
the original Python gateway on both sides, so a host-environment comparison
does not also change the text component. No RM/preemption policy is enabled.
GPU guards read the actual PCI config vendor rather than the cached sysfs
value. A falloff writes the last owned guest and activity to the existing stop
marker; no further GPU guest is started.


Open-loop tails use `enqueue.py submit --tail-config
serve/gpu-l1/production/tail-config.json --pair-only --reuse-native-image
--reuse-built-image IMAGE --text-runtime RUNTIME --preserve-observer-dma` with
the usual immutable capture configuration and text-reference arguments. This
mode skips the closed-loop throughput matrix. The original SGLang worker first
qualifies ShareGPT vectors at every captured bucket and under staggered arrivals
with unique production cache salts. This excludes BF16 vectors whose full stream
depends on batch size or uneven KV sequence lengths. Corpus selection uses only
the original worker, before either Rust service is timed. Both services use the resulting same
text subset and unmodified SGLang native async streaming client. A cheap SSE
parse observer retains token IDs, individual receive timestamps and final text;
all completed replies must pass their independent worker oracle.

The supplied experiment runs three independent Poisson traces at 32, 96 and
192 requests/s, about 4000 requests per rate and repetition, for 128/128 and a
64% 128/128 + 12% each 64/1, 512/1 and 1024/1 mixture. TTFT starts at the
scheduled arrival; submission TTFT and client dispatch lag are also retained.
The stated SLO is scheduled TTFT <= 100 ms and every token gap <= 10 ms. Failed
requests count against goodput over the fixed arrival window; missing first
tokens count as infinite TTFT (a null reported quantile). TBT quantiles use
observed individual token SSE gaps, never averaged coalesced events. Each run
also sends the first strictly checked request after five seconds idle. P99.9
at this sample size has only a few tail observations per run; repetitions are
reported separately. Raw responses and errors stay on the PVC.

An independent corpus can be frozen with `--tail-reference-cache` pointing to a
previous worker-produced `tail-reference.json`; its captured kernel profile must
match. Do not remove more texts based on measured Rust-service failures. Every
mismatched stream still fails the exact token/text gate and contributes zero
goodput. The experiment completes to report all three repetitions and the
mismatch/error counts on both systems. Its end marker distinguishes measurement
completion (`pass_`) from numerical qualification (`qualified`); a completed
experiment with `qualified=false` is not an OS-performance or correctness claim.

The generic adapter can reserve one immutable prefix bank from the existing KV
pool with `modelos_generic_prefix=<tokens>`. It requires captured suffix frames
at that prefix; unsupported layouts fail at boot. `modelos_generic_prefix_enabled=0`
keeps the same reservation without reuse for an ablation. At a fenced chunk
boundary, publication swaps bank ownership rather than copying GPU data. Older
readers defer replacement; cancellation releases their bank only after the GPU
fence. Scope and exact tokens name the key. `/flush_cache` invalidates lookup,
without invalidating an outstanding reader's KV. This is a bounded single-entry
cache, not a radix tree. It remains opt-in pending its complete text gate.

`serve/eval/chunks.py` packs a qualified source capture to its `image/` output
with the GPU lock released. It then removes its recorder spool and temporary
builds, checking repository references and active processes before each
removal. The packed opaque payload, worker token/text vectors and program
metadata are retained. CPU runtime rebuilds consume that payload; changing the
GPU image compiler requires a fresh recording after the spool is retired.
Failed captures retire their unqualified raw data and incomplete output too.
