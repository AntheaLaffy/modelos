# Flash-Next NVFP4 disk-expert streaming control

**Quote 53 corrects the target:** experts must stay in RAM/VRAM and disk holds
cold N-gram rows. The runs here stream experts from disk and **do not meet that
target**. They remain a measured control; see the
[resident-expert experiment](resident-experts.md) for the corrected scene.
The NVFP4 expert file alone is 73.081553 GB, exceeding even 32 GiB + 32 GiB
before any table, attention, KV or runtime allocation.

The earlier scene produced a real Linux control: the unchanged `oom-inference` engine
loads a byte-preserving RadixArk NVFP4 repack in a **30000-MiB RAM guest**, with one
nominal 32-GB RTX 5090. The [complete measured matrix](flash-matrix.md) retains actual
prompt lengths, cold versus warm state, TTFT, output throughput, RSS, device
memory, guest block reads and CPU expert time. Measurements are from g485 /
modelos-vfio, **2026-11-02 UTC**. Runtime uses the explicitly lossy FP8-dense
and BF16-prefill modes listed in the command; this is not an equal-quality
BF16 comparison. No fleet service was modified.

The model identifier matters. The pinned configuration is `qwen4_exp`, 48
layers, 512 routed experts with top-10 routing. The model card describes
**125B main parameters / 6B active**, with approximately 51 GB of additional
FP8 n-gram tables. It is not a measured 360B/27B-active model. The
[repacked checkpoint](https://huggingface.co/jomcgi-org/Qwen3.8-Flash-Next-NVFP4-oominf)
is described by its publisher as preserving the released RadixArk
expert/dense/table bytes. We verified the three repacked files against their
published LFS SHA256 hashes; we did not independently compare every tensor
against the original RadixArk safetensors shards. Its format is specific
to this engine; no new inference or offload implementation was built here.

Research status, g485 target / 2026-11-02 UTC; NVFP4 Flash-Next, RAM and VRAM
limited as above. These are capability findings, not substituted performance
measurements:

| Engine/path | Flags or boundary | Finding |
|---|---|---|
| oom-inference `8f20d68d` | `--experts tiered --io auto`, automatic expert tiers, optional CPU experts | **Executed successfully on sm_120**; VRAM + pinned RAM + O_DIRECT NVMe expert records. Source described sm_120 as untested; compilation alone was not counted as support. |
| vLLM 0.32.0 weight offload | `--cpu-offload-gb`, or group prefetch flags | CPU-pinned weights, not arbitrary expert weight eviction to disk. Insufficient evidence that this weight path fits this checkpoint into 32 GB RAM. |
| vLLM CPU/FS offload | `OffloadingConnector`, `TieringOffloadingSpec`, FS secondary tier | Offloads **KV blocks**, not the 73-GB expert bank. It does not establish weight-capacity feasibility. |
| SGLang hierarchical cache | HiCache host/storage hierarchy | A KV-cache hierarchy; it is not evidence of disk expert-weight serving under this RAM cap. |
| SGLang Paged Experts, upstream docs inspected 2026-11-02 | `--enable-paged-experts --paged-experts-num-resident K`; ModelOpt NVFP4 uses `--moe-runner-backend marlin` | Keeps **all experts in pinned host RAM**, with K GPU slots. The documented host-store requirement exceeds this 32-GB RAM budget for this expert bank; not a disk-expert solution. |
| llama.cpp | GGUF, default mmap, `--n-gpu-layers`, CPU expert placement | A relevant existing mmap/CPU reference. This exact repack is not GGUF; no same-weight Flash-Next measurement is claimed here. The earlier Qwen3-8B partial-offload reference remains in the whole-path report. |
| FreeToken | expert offload / file-backed model paths | Historical one-5090 feasibility is not this NVFP4 checkpoint under a 32-GB guest RAM cap. That exact boundary was not executed here; no capacity or performance claim is imported from the older run. |

Primary boundaries: [vLLM weight-offload configuration](https://github.com/vllm-project/vllm/blob/main/vllm/config/offload.py),
[vLLM KV-offload guide](https://github.com/vllm-project/vllm/blob/main/docs/features/kv_offloading_usage.md),
[SGLang HiCache documentation](https://docs.sglang.io/docs/advanced_features/hicache),
[SGLang Paged Experts and host-memory limits](https://docs.sglang.io/docs/advanced_features/paged_experts),
[llama.cpp server flags](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md),
[FreeToken](https://github.com/FlashML-org/FreeToken), and the pinned
[oom-inference configuration](https://github.com/jomcgi-org/homelab/blob/8f20d68d48fd6ca7a1155f1fe6a619216c995973/projects/oom-inference/docs/guide/configuration.md).

## Memory and storage boundary

The weights are 73,081,552,896 B experts, 51,200,393,216 B tables and
10,077,323,264 B dense weights, plus tokenizer/index metadata. They reside in
`/tmp/modelos-perf/offload-download/flashnext.oom`, copied into the private
160-GiB sparse ext4 image `/tmp/modelos-perf/disks/flashnext.raw`. The first
image allocated 135,469,150,208 B. Large downloads/images use the container
root filesystem, not the nearly full shared `/workspaces` PVC.

QEMU attaches the model disk with **`cache=none,aio=threads`**; guest ext4 is
read-only at `/tmp/offload`. Weight bytes are not supplied through 9p. The
guest's filesystem cache is inside its 30000-MiB RAM cap; there is no swap.
Only this guest's `drop_caches` is used. The inventory reports an NVMe
`CT2000T710SSD8` device; the actual tested path is the private image above.
Host MemTotal is **63,879,676 KiB (~60.92 GiB)**; only 30000 MiB is exposed
to this guest. The physical GPU link supports **PCIe 5.0 x16 (32 GT/s)**.
The later read-only [inventory](results/flash-inputs/hardware.json) sampled
the idle link at 2.5 GT/s; it is not mislabelled as its active transfer rate.
Tables use decimal GB (`10^9` bytes), while MiB uses `2^20` bytes. The same
card's retained NVIDIA inventory reports **32607 MiB total FB memory**;
a 33.4-GB decimal sampled allocation remains within this one nominal
32-GB RTX 5090. No second GPU or hidden host weight cache is used.
The fio results measure the complete guest/virtio/image/storage path, not
the manufacturer's device speed. First-run fio 3.39 measured about **18172
IOPS at QD1** and **419744 IOPS at QD32**, read-only 4-KiB O_DIRECT random
reads over 4 GiB, 15 seconds each. Exact bandwidth/latency and commands are
in the matrix and per-run JSON. O_DIRECT makes page-cache warming
inapplicable to these fio rows.

The first server allocated expert-tier capacities of **25.970 GB VRAM** and
**14.775 GB pinned host RAM** according to `/v1/stats`. Across normal traffic
its sampled traffic RSS maximum was approximately 18.404 GB (100-ms polling);
sampled device memory uses 50-ms polling and includes dense weights,
KV, staging and caches. Linux `VmLck`/`VmPin` reported zero even though the
engine's CUDA-pinned tier was allocated: those proc counters are not a complete
CUDA pin inventory. Raw limits, meminfo and tier statistics are retained.
`RLIMIT_MEMLOCK` soft/hard limits were **8,388,608 / 8,388,608 B (8 MiB)**;
that proc/process limit is not a measurement of the NVIDIA driver's CUDA-pin
allowance. The successful host-tier allocation establishes at least 14.775 GB
of CUDA-pinned cache capacity in this guest; a separate driver-specific maximum
was not measured. The guest physical RAM limit applies regardless.
These are cache capacities, not disjoint permanent weight shards. Disk keeps
the whole backing model; tier contents change during routing and may overlap.
Capacity totals must not be subtracted from model size and called an exact
distinct-resident or disk-only partition. Per-cohort hit/read/CPU-expert counter
deltas expose the placement behavior actually exercised.

## What the measurements say

The first 65-input/16-output B1 request, after a fresh server and guest cache
drop, delivered **1.977 output token/s**, TTFT **7.252 s**, and read **25.747
GB**. Its immediate same-prompt repeat delivered **62.854 token/s**, TTFT
**82.1 ms**, with **zero guest block reads**. Both report zero cached prompt
tokens. Expert residency, rather than KV prefix reuse, explains this particular
warm advantage. It is not a representative cold rate.

At actual 1388 input / 16 output and B4, the explicit-six-CPU-expert run read
**146.593 GB cold-page-cache / 146.631 GB warm-repeat** per 64 output tokens,
about **2.29 GB per output token including prefill**. Throughput was **3.710 /
3.619 token/s**. These bytes are whole guest block reads, not a claim that every
byte is exclusively an expert payload or decode traffic. Table pages and
metadata remain included. The immediate repeat is still disk-bound: warming
does not make a working set larger than the tiers resident.

The follow-up with CPU selection automatic delivered **2.405 token/s cold /
63.799 warm** at 65/16 B1, **7.259 / 8.645** at 363/16 B1, and **3.834 /
3.822** at 1388/16 B4. Its expert-thread CPU counters were zero. This is the
stronger observed Linux offload configuration for several cells; the complete
matrix retains the cases where explicit CPU experts were slightly faster too.
One cold/warm pair per cell cannot certify a statistically significant tuning win.

The independent hardware probe measured 53.3 GB/s host-to-device transfer and
338 microseconds for a CPU expert on 12 threads, versus 52 microseconds to
copy one expert record. Its automatic recommendation disabled CPU expert
compute. Both the explicit-six run and the follow-up with automatic selection
are retained, so this optimization available to Linux is not credited to the
OS design. These are this machine's probe measurements, not vendor figures.

## Layer account and fusion arithmetic

Storage time uses guest `/sys/block/vda/stat`: sectors read times 512, summed
read-service time, and device busy time. CPU expert **core-seconds** use
`/proc/PID/task/TID/stat` for the existing `oominf-expert-*` thread pool; reader
threads and other work are separately counted. API expert record counters
give residency/routing observations. NVML samples device PCIe traffic and
energy; they are sampled bandwidth integrals, not exact memcpy counters.
Nsight CUPTI provides explicit memcpy bytes/durations, launch/allocation API
durations and kernels in the **same client interval**. The tool warns that CUDA
events may be incomplete. Its observed GPU/copy values are diagnostics; an
exact GPU busy fraction and a kernel-deletion ceiling remain **unqualified**.

For the stronger observed automatic-CPU long B4 warm cohort,
`R = 16.746493 s` and disk busy time is `D = 15.900 s`. If the same mandatory I/O and
its observed service cost remain, even eliminating every other cost cannot
beat `R / D`, about **1.053x**. A 1.3x target requires `R' <= R/1.3`, about
12.882 seconds, below this observed disk service time. GPU fusion alone cannot
plausibly deliver 1.3x under that fixed-I/O assumption. This is a disk-bound
conditional ceiling, independent of incomplete CUDA-event coverage. Fusion
that changes the I/O schedule or cache demand needs a new measurement.

For this scene the proposal order is: reduce expert/table reads through
placement and reuse; overlap required reads and PCIe transfers with useful
GPU work; choose CPU versus GPU expert execution using actual transfer/compute
cost; then fuse GPU kernels. The baseline already implements expert tiers,
LRFU replacement, asynchronous reads and cost-based placement. A ModelOS
claim must outperform this tuned Linux path with the same engine/kernels and
the same RAM, VRAM, cache state and quality. A cold/warm difference on Linux
does not establish an OS advantage. Full BF16 Flash-Next token equality is
unavailable under this capacity budget; no model-quality equivalence is claimed.

This is a bounded tuning comparison, not a global optimum: both runs use an
8-GiB host reserve. The existing Linux engine also exposes the reserve, tier
sizes and replacement policies. A lower reserve such as 4 GiB was not measured;
it must be controlled before attributing a future larger expert cache or
placement benefit uniquely to ModelOS.

## Reproduction and cleanup

After preparing the original Linux guest roots as in [reproduce.md](reproduce.md):

```sh
bash serve/perf/prepare-oom.sh       # CPU-only download/build and private disk
PERF_SUITE=flash PERF_PRECISION=nvfp4 bash serve/perf/run.sh oominf
PERF_SUITE=flash PERF_PRECISION=nvfp4 PERF_FLASH_AUTO=1 bash serve/perf/run.sh oominf
PERF_SUITE=flash PERF_PRECISION=nvfp4 PERF_TOOL=nsys bash serve/perf/run.sh oominf
python3 serve/perf/nsys-analyze.py docs/perf/results/<profiled-run>
python3 serve/perf/flash-report.py
```

`run.sh` acquires `flock /workspaces/gpu.lock` for each guest and releases it
before another run. Do not add an outer nested lock. Every guest checks the
GPU vendor afterward and stops on `0xffff`. The build is pinned; the source
model revision, binary hash, initrd and disk boundary are in
`results/flash-inputs/engine.json`. No raw weights, disks or large traces go
into Git. Cleanup is limited to this experiment's private download and disk,
after every owning QEMU exits. The [cleanup receipt](results/flash-inputs/cleanup.json)
records **269,852,598,272 B allocated** removed on 2026-11-02 UTC, after the
[three source hashes](results/flash-inputs/source-sha256.json) matched HF LFS.
Those private weights and image must therefore be recreated before rerunning.
