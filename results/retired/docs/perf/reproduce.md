# Reproduce the performance suite

Environment verified **2026-11-01 UTC**: g485 / `yunwei356/modelos-vfio`, Debian
13 Workspace, Intel Core Ultra 9 285K (24 online cores), RTX 5090 assigned through VFIO. GPU ownership remains with the
existing Workspace, serve, L2 and kexec lanes. No host driver/service installation,
rebinding, reset or host recovery is part of this harness.

For quotes 50-52, use the [prefill/NVFP4 commands](prefill-nvfp4.md#reproduce)
and [Flash-Next image/build commands](flash-offload.md#reproduction-and-cleanup).
After measurements, the private Flash weights/image were removed and 2.27 GB
of this lane's CUDA ComputeCache files on the shared PVC were copied,
hash-verified and cleared. The [cleanup receipt](results/pvc-cache-cleanup.json)
records their container-root backups. SDKs, guest roots and raw traces remain;
later launches may rebuild those caches. These cleanup actions occur outside
every reported request interval.

## Prepare images and environments

The ordinary-Linux image reuses the qualified stock kernel, modules and firmware
from [GPU reference preparation](../gpu-serve/README.md#reproduce-the-reference).
Run that preparation first if its artifacts do not exist. Keep the driver
615.78.08, the stock kernel 6.12.113+deb13-amd64, and the reference module/source
pins together. `serve/perf/prepare.sh guest` builds its own initramfs and guest
root; it does not change the reference or other lanes' boot artifacts.

```sh
cd /workspaces/repository
serve/perf/prepare.sh vllm
serve/perf/prepare.sh sglang
serve/perf/prepare.sh trtllm
serve/perf/prepare.sh cuda
serve/perf/prepare.sh mpi
serve/perf/prepare.sh guest
serve/perf/prepare.sh megakernel
serve/perf/prepare.sh ncu
python3 serve/perf/prepare-l1.py
```

All preparation is CPU/network/file work. The Python environments are separate
under `/workspaces/venvs/perf-{vllm,sglang,trtllm}`. Python is 3.12.16; vLLM is
0.32.0, SGLang is 0.5.23, TRT-LLM is 1.2.1. Each successful installation retains
`/workspaces/build/perf/<backend>-freeze.txt`. Runs copy that to `requirements.txt`;
for exact package reproduction, create a fresh owned venv with the same Python
and use `uv pip sync --python <venv>/bin/python <run>/requirements.txt`, adding
`--extra-index-url https://pypi.nvidia.com` for TRT. The engine's dependency set
is preserved instead of forcing all engines to one Torch version.
The bounded [build inventory](results/build-environment.json) records the
actual CUDA SDK package versions, extracted OpenMPI package hashes, selected
guest runtime file hashes and CPU/tool identity. It is a selected artifact
inventory, not a full immutable rootfs digest.

The shared offline compiler is CUDA 13.0.88 with CRT/NVVM 13.0.88, runtime
13.0.96, CCCL 13.0.85, cuRAND 10.4.0.35 and cuBLAS 13.0.0.19 headers.
This avoids the real observed failure where pip selected
NVCC 13.4 with CUDA 13.0 runtime headers. Runtime Torch CUDA versions are reported
separately. GPU compilation uses the engine's selected SM120 path. The guest
root includes the matching driver's PTX JIT/NVVM, libcuda, GPU compiler and NVML
libraries; missing PTX JIT prevented graph capture in an early run and is not
an engine performance result.

TRT uses the CUDA-13 Torch 2.9.1, Torchvision 0.24.1 and Torchaudio 2.9.1 wheels
from the official PyTorch cu130 index;
the PyPI default Torch CUDA-12 wheel cannot satisfy its native CUDA-13 bindings.
PyArrow is pinned to 19.0.1 for this environment's NumPy-1 ABI. TRT's native
bindings require OpenMPI `libmpi.so.40`; an MPICH library is not
a replacement. `prepare.sh mpi` downloads/extracts Debian packages into the
perf artifact directory, records package hashes and installs nothing on the
host. The guest image contains OpenMPI binaries/runtime files, selects this
library explicitly and restricts its single-rank MPI transport to loopback.
Its spawned worker must find CUDA/NCCL/NVSHMEM/Torch/TRT shared libraries in
the image loader path, since the worker did not retain the parent's complete
library environment. `root-trtllm` holds these engine-specific library links;
other engines use `root`. Both derive from the same Debian/driver root.
The optional GPU
profiler is Nsight Compute 2026.3.1.2, with a checked package SHA256.

The guest root is an owned copy of the Workspace's Debian `/usr` plus required
runtime files and driver libraries. It is exported read-only over 9p; only
`/workspaces` is shared read/write. Guest `/tmp`, `/run` and `/dev/shm` are tmpfs.
Debian's `/etc/alternatives` symlinks are included for the C++ compiler; the CUDA
toolkit has the normal `lib64` and unversioned cudart linker aliases. These are
needed by JIT compilation and do not disable engine optimizations.
9p uses cache=loose to avoid attributing uncached Python/library loading to the
runtime. Do not edit a measured workload's files or environment while its guest
is running. The image hash list, complete QEMU command and script hashes are
recorded per run. This is a VM/Python baseline image, not a claimed NGC container
benchmark. Exact alternative container images would be distinct configurations.

The L1 instrumentation snapshots generator/arithmetic sources from full commit
`c9dc6f8c6572ea453ef464835c96bcf2ff0ae7c0`, then adds phase timestamps only in
the owned build directory. Clang 19.1.7 emits PTX and the pinned run environment's
PTXAS 13.4.92 assembles SM120. This compiler path is distinct from the common
server JIT toolkit above. A rebuild from the snapshot reproduced the measured
cubin bit for bit; [rebuild evidence](results/20261101T185548Z-l1/rebuild.json)
records the hashes. It does not read a concurrently edited generator as if it
were the original measured source.

The model cache comes from the existing [Qwen preparation](../gpu-serve/l1.md#reproduce-qwen).
The harness uses its pinned local checkpoint offline, with no remote model-code
execution or gated Llama download. Large weights, roots, libraries and raw traces
remain outside Git.

## Run and tune

```sh
serve/perf/run.sh
serve/perf/run.sh megakernel profile l1 ncu
PERF_TOKEN_BUDGET=2048 serve/perf/run.sh vllm sglang
PERF_TOKEN_BUDGET=16384 serve/perf/run.sh vllm sglang
PERF_TOKEN_BUDGET=2048 serve/perf/run.sh trtllm
PERF_TOKEN_BUDGET=16384 serve/perf/run.sh trtllm
PERF_ATTENTION=xqa serve/perf/run.sh sglang
PERF_ATTENTION=triton serve/perf/run.sh sglang
PERF_PROFILE_ONLY=1 PERF_ATTENTION=triton serve/perf/run.sh sglang
```

`run.sh` acquires **`flock /workspaces/gpu.lock` separately for every guest**.
Do not wrap `run.sh` in a second flock. A single run retains the lock through
guest exit and checks of all four assigned PCI functions and bindings. Every
guest must leave the GPU vendor as `0x10de`; `0xffff` creates the shared
`/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT` marker and stops the suite.
The runner never attempts recovery. A backend failure with healthy hardware
records failure and allows other baselines to run. The default safety timeout
is 3600 s per owned guest; `PERF_TIMEOUT` changes it. It kills only its own QEMU
and records the exception/PCI result.

`PERF_PROFILE_ONLY=1` skips the traffic matrix and profiles one fresh 128/32
request after warmup, useful when a selected engine already has its uninstrumented
matrix. Its profile is diagnostic and is not a replacement throughput run.

SGLang's [versioned attention guide](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/attention_backend.mdx)
identifies TRTLLM MHA/XQA decode as an SM120 option and recommends page size 64.
The XQA profile sets those two arguments; the Triton profile uses the documented
alternative backend. Other engine settings remain as recorded in the commands.

The measured guests have four vCPUs and 24 GiB RAM; vCPUs are not pinned to
specific physical P/E cores. These are controlled virtualized baselines, not
proof of the machine's maximum bare-metal capacity. Larger CPU allocations
and host-affinity sensitivity remain unmeasured. They use OVMF and the four
already assigned VFIO functions. Runs are sequential; persistent caches under
`/workspaces/build/perf/home-<backend>` avoid needless recompilation between
tuning runs. Startup, model load, compilation and warmup are excluded from warm
metrics. No guest or server is retained after its run. Other owners' guests,
sources, configurations, result files and worktrees are preserved.

## Metric contract

The server client submits deterministic token IDs, avoiding tokenizer timing.
The fixed-shape matrix is input/output 32/32, 128/128, 512/128; synchronized
batches are 1, 4, 16, 64 with three repeats and at least 32 requests per cell.
New random prompt IDs are generated per cell to avoid accidental repeated-prefix
hits while keeping each backend's native cache enabled. Open-loop 128/128
arrivals are equally spaced at 8, 32 and 128 requests/s, 128 requests each;
there is no client semaphore hiding queueing. Open-loop load levels reuse the
same fixed prompt set, so later levels may have warm native prefix-cache hits;
this is distinct from the unique-prompt closed-loop matrix. This finite arrival train does
not by itself establish long-term maximum sustainable load.

TTFT starts at actual tokenized request submission and ends at the first
nonempty token event, including HTTP, scheduling, prefill and delivery.
Scheduled-arrival-to-first-token latency and client dispatch delay are separate
metrics; the old arrival-based TTFT uses the boundary documented in the
[A07/A08 corrections](metric-corrections.md).
ITL uses consecutive single-token event timestamps. vLLM and SGLang return
delta token IDs, so the benchmark does not request costly logprobs. TRT 1.2.1's
completion protocol rejects logprobs; its adapter instead uses the documented
`detokenize=false` mode, which returns delta token IDs. Thus TRT's HTTP boundary
excludes text detokenization, unlike the other two adapters. This difference
must be retained in comparisons; it is not silently attributed to GPU kernels.
If a chunk contains multiple tokens, is text-only, or totals disagree with
authoritative usage, its true per-token ITL is unknown. Such a cell has unknown
point SLO goodput rather than invented equally spaced tokens. The consolidation
retains a lower bound from exactly observed passing requests and an upper bound
including otherwise eligible requests with unobservable internal token intervals.
P50/P99 use nearest rank over actual observed samples, with sample counts
retained. A server ITL percentile only describes the exactly observable subset
when some requests bundle tokens; it is not the entire cell's true ITL tail.

The declared per-request SLO is TTFT <= 1 s and **every** observed ITL <= 50 ms,
with the full requested output completed. Goodput counts only output tokens
or completed requests meeting that SLO divided by the declared goodput window.
For open-loop N requests at rate r, that is the half-open scheduled arrival
window `[first_due, first_due+N/r)`. Responses are drained afterwards; record
arrival span, endpoints, actual drain and drain-inclusive output throughput
separately. Closed-loop batches instead use complete synchronized batch-cycle
time including the final drain, and are explicitly labeled as that boundary. This
is stricter than merely accepting a pooled P99. Errors and early stops do not
silently disappear. Eager/megakernel goodput has a direct-ID, fixed-batch boundary
and must not be compared as if it included serving transport or queues.

Server CPU/token is user+system CPU delta for the persistent guest server and
its process descendants, divided by completed output tokens; client CPU is
separate. Eager and megakernel CPU use the local process CPU clock. The manifest
also records physical-host QEMU CPU over **boot through exit**, including
initialization/warmup; it is not labeled steady serving CPU/token.

The host-CPU follow-up brackets every serving/eager cell with physical-host
`/proc/<QEMU PID>/stat` user+system counters, including guest execution and all
QEMU threads. The guest sends a uniquely numbered serial marker; the controller
samples the counter and atomically publishes a uniquely named response through
the existing shared Workspace. The guest waits for that response before the
timed traffic starts, then requests a second sample after draining the cell.
No guest/host clock synchronization or interpolation is used. Endpoint values,
PID, host monotonic timestamps, clock-tick resolution, guest round-trip times,
CPU delta and the complete host window remain in each metric row. A missing
response fails the run instead of inventing CPU cost. An independent
[psutil counter check](results/host-cpu-counter-check.json) cross-checks the
host parser against a live QEMU process.

`host_qemu_cpu_seconds_per_output_token` divides that bracket's actual CPU delta
by completed output tokens. It includes the guest client, server, guest kernel,
NVML monitor, device emulation/KVM and the boundary rendezvous; it excludes boot,
load/warmup, the outer controller and unrelated host services. The bracket is
slightly wider than the traffic/energy interval, so report its actual excess
duration and counter resolution. Do not subtract guest server CPU and call the
difference OS overhead: the two counters cover different work and boundaries.
Older rows have unknown per-cell physical CPU; their boot-to-exit total is
never substituted. Whole-machine/gateway accounting and the matched ModelOS
control remain necessary before an OS CPU-efficiency claim. No package or
process merely existing counts as acceptance.

GPU utilization from NVML is a coarse sampled activity percentage, not exact
busy fraction or SM occupancy. `trace.py` measures the GPU activity interval
union separately, and uses SGLang's GPU step annotations to split prefill from
decode when those annotations exist. It retains both the trace and analysis
script SHA256, step counts, window boundaries and per-kernel totals. CPU
annotation durations overlap GPU activity and are not added to it.
Energy is the board's NVML total-energy counter when exposed,
otherwise a 50-ms sampled-power trapezoid. Both retain the actual energy
interval and method; no host or whole-machine joules are inferred. Missing
power/energy counters produce null tokens/J. Monitoring overhead and finite
tail/energy sample intervals are disclosed in the raw results.

## Profiling and evidence

```sh
python3 serve/perf/trace.py /workspaces/traces/perf/<run>/eager-trace.json \
  --steps 128 --out docs/perf/results/<run>/trace-summary-v2.json
python3 serve/perf/trace.py /workspaces/traces/perf/<run>/profile/<engine-trace>.json.gz \
  --steps 32 --out docs/perf/results/<run>/trace-summary-v2.json
python3 serve/perf/report.py
```

vLLM profiles come from `/start_profile` and `/stop_profile` after the matrix.
Summarize the engine's GPU trace, not a frontend-only trace. Record the actual
number of forward steps and whether the span includes prefill. NCU produces
`ncu.csv` for a single warmed eager forward at position 129, with actual DRAM
counters. Replay/profiler latency is excluded from the baseline matrix.
CPU/API summaries select every intersecting interval and clip both ends of the
GPU window. Original `trace-summary.json` files remain historical evidence;
the corrected summaries use the distinct `trace-summary-v2.json` name.
Serving `corrected-metrics.json` files retain source and raw-input hashes.
The attempted custom megakernel Kineto step deadlocked and has no qualified
trace; the final adapter does not repeat that diagnostic. SGLang profiling uses
its `/start_profile` CPU/GPU options in profile-only mode.

Each run directory holds its console, manifest, commands, environment and small
machine-readable metrics. Raw per-request timestamps/IDs, compiler caches and
large profiles are under `/workspaces/traces/perf/<run>` or the perf build cache.
Reports identify each trial and its recorded outcome. Do not stage raw
weights, VM roots/disks, cores or Python caches. Use explicit owned paths,
Workspace Git identity, `git pull --rebase` before each commit and normal pushes.
