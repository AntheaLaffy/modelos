# Minimal kernel-only Qwen3 serving

A CPU Qwen3-0.6B token service runs entirely in ring 0 in a four-vCPU,
4-GiB QEMU/KVM guest. There is no guest user executable, `/sbin/init`,
initramfs, model filesystem, or per-request process/address space. Linux
kernel threads, kernel page tables, memory allocators and TCP/IP remain.
This is a functional serving skeleton, not the finished GPU runtime.

The lane owns `serve/`, `kernel/patches/serve-*`, this report and the separate
`/workspaces/src/linux-serve` tree. Builds use four jobs. The VM has no GPU
and changes no host or cluster configuration. Its temporary endpoint binds
only the Workspace's loopback interface through QEMU user networking; it is
not a public model service or a production deployment. The owner is this
serve lane; `serve/client.py --stop` tears down its own VM via QMP.

## Model, layout and reference (S1)

The public [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) checkpoint
is pinned to `c1899de289a04d12100db370d81485cdf75e47ca`. The flat weight file
is **1,192,235,008 bytes**, outside Git under `/workspaces/models/qwen3-0.6b`.
[reference.json](reference.json) records checkpoint/flat SHA256 hashes,
architecture and the exact input/output tokens. No expected output tokens
are present in the guest's model file or inference engine.

`serve/prepare_model.py` stores checkpoint BF16 values without quantization
or rounding; activations, accumulation and KV are FP32. The
[model configuration](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json)
has hidden size 1024, MLP 3072, 28 layers, 16 query heads, eight KV heads,
head dimension 128 and vocabulary 151936. Query projection size is 2048,
which differs from the hidden size. Input embeddings and output weights
are tied. RMS epsilon is 1e-6 and RoPE theta is 1,000,000.

The little-endian file starts with a 4096-byte header. Prefix `<8s10I5Q>`:
magic `MOSQ3B1\0`, version, hidden/MLP/layer/head/KV/head-dimension/vocabulary/
maximum-sequence dimensions, reserved word, total bytes, embedding offset,
final RMSNorm offset, cosine offset and sine offset. Each layer record has
11 uint64 offsets: input norm, post-attention norm, Q norm, K norm, Q/K/V/O
projections, gate/up/down projections. Tensors start on 64-byte boundaries;
BF16 matrices are row-major. FP32 cosine/sine tables are [256,64].

The independent reference is Hugging Face Transformers 4.51.3 with
Torch 2.8.0+cpu, FP32 parameters and eager attention, using four CPU threads.
Five chat prompts use the pinned tokenizer with thinking disabled. Greedy
argmax produces exactly 64 new tokens per prompt without EOS early stop.
An additional single-BOS case supports the 100-request arena test.

## In-kernel engine (S2)

`serve/qwen_fp.c` implements GQA, causal attention, RMSNorm, QK-norm, RoPE,
SwiGLU and the tied output head, following the
[upstream architecture](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py).
AVX2 expands BF16 weights and performs FP32 matrix-vector products, using
explicit FMA. Softmax/SiLU use an internal range-reduced exponential
polynomial; no libc, libm, Torch, Python or BLAS runs in the guest.
Different summation orders do not promise bit-identical logits. The tested
greedy token IDs nevertheless match the FP32 reference exactly.

The floating-point translation unit alone is compiled with AVX2/FMA enabled.
Every call into it is bracketed by `kernel_fpu_begin()` / `kernel_fpu_end()`
on a bound kernel worker, following the
[kernel floating-point API](https://docs.kernel.org/core-api/floating-point.html).
Embedding, each transformer layer and the output projection are separate
sections. Allocation, sockets, logging, cancellation checks and rescheduling
occur outside these sections. CPU AVX2 and FMA are required. There is no
claim of optimized prefill or memory-bandwidth efficiency.

QEMU's generic loader places the flat file at guest physical 0x40000000
before boot. `memmap=1280M$0x40000000` excludes a 1280-MiB range from the
normal allocator. The kernel validates header dimensions and tensor bounds,
then maps it WB with `memremap()`. No block device, initramfs, file open or
user-space weight loader is involved. The reserved range is included in the
4-GiB guest allocation, not additional guest RAM.

The same C engine is also built as a Workspace executable by
`serve/check_host.py`; [host-check.json](host-check.json) records its
independent 5 x 64 comparison before kernel integration.

## Request domains and transport (S3/S4)

A domain owns its prompt, generation budget, KV and scratch arena. Limits:
eight admitted domains, 128 prompt tokens, 128 new tokens, total context
at most 256 tokens. Allocation size is fixed at admission from the request's
context budget. Shared model weights are immutable. The KV allocation is
`2 * 28 * capacity * 1024 * sizeof(float)` plus scratch state; no page table,
PID or user address space belongs to a request.

Four workers are pinned one per vCPU. A locked round-robin ready queue hands
each worker one token step (including prefill), then requeues unfinished
domains. A domain can move between workers; at most one worker owns it at a
time. Cancellation is observed between transformer layers and before token
emission. Completion frees its arena before reporting DONE; the connection
owner then releases the domain descriptor. Socket failure also cancels and
reclaims the domain. Sixteen control connections are allowed; their kernel
threads handle admission/cancellation, not inference. This still uses Linux
kernel-thread scheduling and shared kernel virtual memory internally.

The transport uses virtio-net, IPv4 TCP and kernel socket APIs. Static guest
configuration is 10.0.2.15/24; QEMU forwards an ephemeral Workspace loopback
port to guest TCP 7373 with restricted user networking. Tokenization and
text decoding live in `serve/client.py` outside the guest.

Every frame has four little-endian uint32 words: magic `0x31534f4d`, opcode,
request ID and argument. One generation request per connection:

| Opcode | Argument and following data |
| --- | --- |
| SUBMIT = 1 | prompt length; followed by uint32 budget and prompt token IDs |
| CANCEL = 2 | zero; same request ID on its existing connection |
| STATS = 3 | zero; separate connection |
| TOKEN = 16 | one generated token ID; streamed immediately |
| DONE = 17 | 0 = budget exhausted, 1 = cancelled, 2 = transport failure |
| STATS reply = 18 | active arenas; then ten uint64 counters: live descriptors, arena bytes, admitted, released, peak active, tasks with mm, four worker step counts |
| ERROR = 19 | positive errno; invalid budget returns EINVAL |

Relative to the pinned trimmed baseline, explicitly enable `NET`, `INET`,
`NETDEVICES`, `NET_CORE`, `VIRTIO_NET` and `IP_PNP`; the last configures the
static IP from the command line without a user-space network utility.
Virtio PCI, SMP and serial were already enabled. IPv6, netfilter, packet
and Unix sockets, XFRM and DHCP/BOOTP/RARP remain disabled. Dependencies
selected by Kconfig are recorded in [config-diff.txt](config-diff.txt).
The complete resolved config is [serve/kernel.config](../../serve/kernel.config).

## Kernel specialization and evidence (S5)

Linux v6.18.57 is pinned to
`2ff600d29ee478d0a8d46ef8a58afb5e038fe692`. The builder applies the original
ModelOS entry/Rust-hook patches from project commit
`3e2e2c4c10458ac6a3b202b3d225fbf6254dd5c6`, then our frozen copy of the trim
lane's user-entry deletion patch pinned at project commit `7bc9d72`, then
the serve hook and network/user-helper deletion patches. The builder reads
the pinned patch from Git, never from the trim lane's changing worktree.
Only the independent Linux tree is patched.

`CONFIG_MODELOS_KERNEL_ONLY=y` removes syscall dispatch, exec and user-return
code from the build; dead-section elimination removes unreferenced helpers.
`X86_VSYSCALL_EMULATION` must also be disabled: its emulator otherwise links
against the removed gettimeofday/time/getcpu syscall wrappers. Our network
patch additionally omits socket/getrandom syscall wrappers, kernel_execve,
the usermode-helper object and the default-rootfs initcall; orderly shutdown
uses direct kernel poweroff/restart rather than launching a user program.
The initial
trial's panic tripwires were discarded after operator quote 26; the final
image uses compiled-out user execution paths. The final acceptance checks
that syscall/exec/user-return symbols are absent from `vmlinux`, not merely
that those paths were unused. Initramfs and executable-format configs are
disabled. The boot command has no `-initrd` and no guest root filesystem.

The kernel's internal task with PID 1 is a kernel supervisor created with
`kernel_thread()`; it starts bound workers and the listener then sleeps.
It never executes `/init` or another program. Serial logs show CPL 0 and
`mm=none` on all four workers, and every sampled task scan reports zero
user address spaces. This does not mean Linux task structs, internal MM,
VFS/socket infrastructure, interrupts or kernel page tables disappeared.
The Rust hook is disabled for this C CPU prototype.

Final deletion-image acceptance on 2026-10-31, QEMU/KVM, four vCPUs,
4 GiB guest RAM:

| Check | Result |
| --- | --- |
| Kernel image | bzImage 1,373,184 bytes (1.310 MiB); vmlinux 12,769,280 bytes |
| Independent HF comparison | All 320 generated token IDs match (five prompts x 64) |
| Concurrent execution | Four complete 64-token streams match; fifth cancelled after 4 matching tokens; peak five active domains |
| After 100 additional requests | 110 admitted / 110 released cumulatively; active arenas, live domains and arena bytes all zero |
| After every test | 115 admitted / 115 released; active/live/arena bytes = 0/0/0 |
| Execution context | Four workers CPL 0, mm=none; task scans show zero user address spaces |
| Binary/config checks | No forbidden syscall/exec/user-return symbols; INITRD and executable formats disabled |
| One-stream functional throughput | 5.525 tokens/s (64 tokens / 11.583 s) |
| Four-stream aggregate functional throughput | 13.889 tokens/s (256 tokens / 18.432 s) |
| Cleanup | QMP quit; QEMU exit status 0 |

Throughput includes prompt prefill and TCP delivery, excludes model loading,
boot and client tokenization. These are single functional measurements on a
shared host, not performance claims or isolated benchmark results. The host
engine check completed before these throughput measurements. Console
`SERVE_READY` appeared at kernel timestamp 0.762 s; this excludes QEMU startup
and model-file loading and is not an end-to-end boot-time measurement.

Example output decoded in the Workspace from the guest's actual streamed
IDs (prompt: "Explain how rain forms in at least 200 words.", fixed budget
64 new tokens):

> Rain forms when water vapor in the atmosphere condenses into liquid droplets.
> This process occurs when warm, moist air rises and cools, causing the water
> vapor to condense into droplets. The condensation happens at a temperature
> below the dew point, which is the temperature at which the air becomes
> saturated with water vapor

The fixed token budget ends this excerpt; it does not claim to satisfy the
prompt's requested 200-word length.

Final console excerpts:

```text
SERVE_MODEL bytes=1192235008 BF16=1 layers=28 userspace_tasks=0
SERVE_USER_ENTRY compiled_out=1 no_initramfs=1
SERVE_WORKER cpu=0 actual_cpu=0 cpl=0 mm=none
SERVE_WORKER cpu=1 actual_cpu=1 cpl=0 mm=none
SERVE_WORKER cpu=2 actual_cpu=2 cpl=0 mm=none
SERVE_WORKER cpu=3 actual_cpu=3 cpl=0 mm=none
SERVE_READY port=7373 workers=4 max_domains=8 no_userspace=1
```


[results.json](results.json) contains actual generated IDs, measured durations,
allocation counters, image/config hashes and final checks.
[boot.log](boot.log) and [tests.log](tests.log) retain the final console and
client evidence. Arena accounting tracks requested arena bytes and live
domain descriptors; it is not a general proof that every kernel allocation
is leak-free. Cancellation can race with already transmitted tokens, so the
test verifies an exact reference prefix and fewer than 64 output tokens.

An earlier full run used panic guards and was not accepted as the final
quote-26 result. Final results here come from the rebuilt deletion version.

## Reproduce and lifecycle

Run all commands inside the Workspace from `/workspaces/repository`.
Dependencies: GCC/binutils, make, kernel build prerequisites, QEMU x86/KVM,
Python venv, and enough PVC space for the private Linux tree/model/build.
Build and download artifacts stay outside Git. No GPU tools are needed.

```sh
python3 -m venv /workspaces/venvs/serve
/workspaces/venvs/serve/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
/workspaces/venvs/serve/bin/pip install transformers==4.51.3 safetensors==0.5.3 numpy==2.2.6 huggingface-hub==0.30.2
/workspaces/venvs/serve/bin/python serve/prepare_model.py
/workspaces/venvs/serve/bin/python serve/check_host.py
# Requires the trim lane's pinned source checkout as a read-only clone source.
nohup serve/build.sh > /workspaces/logs/serve/kernel-build.log 2>&1 &
# Wait for a successful build before starting this one VM.
nohup python3 serve/boot.py > /workspaces/logs/serve/vm-controller.log 2>&1 &
/workspaces/venvs/serve/bin/python serve/client.py --test
/workspaces/venvs/serve/bin/python serve/client.py --prompt 'Explain what a kernel does in one sentence.' --budget 64
/workspaces/venvs/serve/bin/python serve/client.py --stop
```

The model path and VM dimensions are explicit in `boot.py`. `vm.json` records
the selected loopback port and process; a lane-specific lock prevents duplicate
serve VMs. `--stop` sends QMP quit only to this VM. Tests do not start a
persistent daemon, publish an endpoint, or register a gateway model.
Acceptance ended with this VM stopped; weights/builds remain on the PVC for
reproduction. Run the test on a fresh boot to reproduce the counters below.

## What remains for the GPU path

This proves token transport, domain admission/cancel/release, model loading
and actual greedy inference, all in ring 0. It has no GPU execution, DMA,
firmware bring-up, GPU fault recovery or cross-request device isolation.
There is no CUDA user space or libcuda plan. Following operator quotes 26--28,
the next GPU experiment belongs on g485 using the separately owned Coder
passthrough template; this CPU lane makes no host or passthrough changes.

The next runtime step is to compile/load GPU kernels ahead of serving and
submit commands directly through a modified NVIDIA open kernel driver. Add
only the required PCI/DMA/IOMMU/firmware/GSP and synchronization support,
then bind GPU buffer and queue lifetimes to the same request domains. First
validate one command completion and one layer against these references,
then whole-model token equality, concurrent cancellation and buffer
reclamation. A production path still needs bounded queue admission, device
fault handling, authentication at the external gateway, broader numerical
coverage, a longer-context layout and a mature GPU megakernel backend.

## Current public kernel source

`serve/build.sh` uses LLVM and the public fork pinned in `serve/sources.env`.
It no longer applies the historical v6.18.57 application patches. The public
`init/modelos_serve/` application must match the host reference files in
`serve/`. The current network profile starts from the trim lane's CPU config
and enables PCI/MSI, virtio PCI/net, IPv4, static IP configuration and the
kernel TCP application. It keeps user execution and initramfs disabled.
`kernel/audit-entry.py` runs on every completed build.

The same request-domain/TCP implementation now has a GPU backend selected by
`CONFIG_MODELOS_L1_TCP`. See [L1 GPU serving](../gpu-serve/l1.md) for replayed
bring-up, the bounded GPU arena pool, drain protocol and GPU acceptance.
`L1_TCP=1 bash serve/gpu-l1/build-modelos.sh` builds that profile; the CPU
profile and its four-GiB VM remain available through `serve/build.sh`.
