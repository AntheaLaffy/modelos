# Retained DPS Request KV and cursor across a planned kernel handoff

Six independent GPU request arenas now survive one Linux→ModelOS kexec, using
the qualified Qwen DPS/TMA backend's native `start_pos`. In six successful
guests (three each at output 8 and 32), all 36 requests continue to their exact
reference suffix without replaying their prompts. A seventh guest with a
checksummed but inconsistent cursor rejects before any new GPU command.
All **19,172** numerical comparisons pass: **2,724** execute in ModelOS,
including **1,968 genuinely resumed tokens** and 756 recomputation-control tokens.
These are bounded C2 request-state results, not a complete service, RM lifecycle,
or best-system throughput result.

## Why this step

The earlier [DPS experiment](../dps/README.md) preserved an instance but began
new whole requests after kexec. The earlier scalar functional engine could retain
request KV, but was not the chosen mature performance backend. This experiment
closes that gap with the selected engine and the [conservative free-page
transfer](../buddy/README.md) already validated in the previous step. It does not
repeat the 8 GiB overwrite workload or promote RAM-only retention to request
continuity. The rejected alternative was another instance-only reboot: that would
not change the C2 decision. A matched Linux live-upgrade/external service recovery
comparison is stronger final evidence and remains a distinct integration task.

## Execution and retained state

Use upstream Qwen DPS commit `5bb05f54c1339a8d1ccc8968ca2278772f38b120`,
[its source](https://github.com/emmanuelalo52/Qwen3-0.6B-megakernel-RTX-5090/tree/5bb05f54c1339a8d1ccc8968ca2278772f38b120), and the frozen prior
TMA adapter/root from ModelOS `9df5feb5fc5fc26a0e490f25d6c93939818ade4f`.
`prepare.py` preserves the upstream math namespace and scheduler byte-for-byte,
and copies identical TMA/scheduler/layout headers. Only the necessary queue
adapter changes: expose native `Params.start_pos`, select a 64 MiB GPU scratch/KV
slot, and implement a no-math GPU queue probe. Upstream attention already indexes
KV and RoPE by `start_pos + step`; no attention/GEMM arithmetic or precision
change is introduced. Source attribution remains in the generated upstream file;
our adapters retain their MIT/GPL license headers.

Full Linux loads one 1,192,235,008-byte FP16 weight image, the cubin, and one
7×64 MiB GPU scratch allocation. Slots 0–5 belong to the six requests; slot 6 is
reserved for a recompute control. One already-launched 170-CTA/320-thread persistent
executor serves commands serially; request states coexist, not six simultaneously
computing streams. Dynamic shared memory is 81,920 B; this adapter compiles to
142 registers/thread and zero spills. Its code generation differs from the prior
168-register adapter; no speedup over that binary is attributed to the OS.
The four full Linux rounds requalify the modified adapter against every reference.

Each source request is then checked in split-prefix / one-next-token / suffix
form on Linux, before recomputing a fresh prefix for the real handoff. The
source stops at `d` outputs (8 or 32). KV contains positions through
`n_prompt+d-2`; output `d-1` is the next fed token at position
`n_prompt+d-1`. Source records actual GPU-produced last tokens, not fabricated
reference seeds for the handoff. The producer parks and never writes again.

The preserved named `modelos-dps` region contains the existing instance handoff
and, at offset 4096, a 224-byte versioned/checksummed request record. Each of six
32-byte cursors includes ID, generation, slot, case, emitted count, next position,
last token and remaining output budget. The publisher transfers these from a
264-byte full-Linux preparation bundle. The GPU queue remains in pinned host
RAM; model code/weights/KV and the real device TMA helper stay in VRAM at their
existing GPU VAs. KHO carries physical region discovery; the inherited compatible
GPU context/mappings remain live. No old CPU task/lock or live RM pointer is
adopted by the consumer.

Commands 1–24 are whole-request qualification, 25–42 are Linux split controls,
and 43–48 park the six prefixes. Shutdown probes 49 and 50 run a GPU barrier and
acknowledgment without executing DPS math or touching any KV. This replaces the
old full-request probes, which would destroy parked request data. The published
instance checksum is updated after each probe. PCI bus master remains enabled
through the previously measured keep-shutdown/keep-master path.

The receiver validates KHO, instance version/checksum, serial 50, probe result,
reserved queue PA, PCI master and every request field/checksum before submission.
A valid checksum alone does not authorize an inconsistent next position. It first
issues one token for each retained request, then each remaining suffix; inputs
come from retained cursor/GPU outputs. Concatenating source prefix and actual
target next+suffix must exactly equal the independently generated HF FP32 IDs.
The receiver finally recomputes each prompt through output `d+1` in slot 6, with
the same engine, to measure the work saved by retaining KV. This is a component
ablation, not a tuned Linux/SOTA baseline or an OS superiority comparison.

The existing source buddy snapshot/receiver exclusion code is unchanged except
for validating the new terminal instance serial 50 under the request option.
All source non-scratch in-use pages remain retained, all new boot reservations
and scratch are protected, and validated source-free pages are returned. In this
matrix 12.746–12.829 GiB is returned and 2.165–2.248 GiB remains reserved outside
scratch (see exact byte receipts). This is not a GPU-only minimum. The separate
8 GiB arena capacity evidence belongs to the prior experiment. This consumer
omits that arena diagnostic, so it does not emit `KEXEC_FREE_CAPTURE_DATA` and no
ancillary QMP bitmap file exists here; no missing capture is called a new bitmap
validation. Runtime free-page validation and its prior original-byte evidence
are explicitly distinguished.

## Completed matrix and timing

All six reference cases run: five real prompts with 64 outputs and the pinned
128-input/128-output case. Each successful VM has 48 checked source commands
and 18 target commands. The malformed-cursor guest has the same source work and
zero target commands. Every source/target image, source initramfs, weights and
cubin is identical across cells; flags select split and the one cursor corruption.
All guests are 16 GiB / 4 vCPUs under QEMU/KVM and the shared GPU flock. Every
exit is normal with vendor `0x10de` before/after; no own guest remains.

| Output boundary | kexec→first valid resumed token s, median (range), N=3 | Source-quiesce marker→token s, median (range), N=3 | Retained next command ms, median, 18 observations | Recompute prompt→same next token ms, median, 18 observations |
|---|---:|---:|---:|---:|
| 8 | 0.403 (0.402–0.502) | 0.704 (0.703–0.803) | 4.548 | 37.316 |
| 32 | 0.403 (0.402–0.403) | 0.403 (0.403–0.602) | 4.504 | 65.303 |

Host polling resolution is **100 ms**, so the three-decimal values are raw
marker differences, not millisecond accuracy. The first-token endpoint is case
0's checked next-token command in this serial console experiment. No network
frontend receives this token; this is not external streaming TTFT/ITL. The source
quiesce marker occurs after all six prefixes are parked and before manifest
publication and the shutdown probes. That interval includes publication wait,
shutdown, receiver boot/reclaim and next-token compute, but excludes initial
preparation, earlier prefix computation, image preloading and gateway reconnect.

The inherited source init waits for its publisher file at 1 s polling intervals.
Observed quiesce→kexec portions are about 0.301 s for split8 and 0–0.201 s for
split32, so the different source-quiesce medians must **not** be attributed to
KV length or the OS. Kexec→token is about 0.4 s at either split. These N=3
observations establish functionality and bounded sample times, not P99, a 1.3×
service advantage, or recovery from arbitrary failure.

Per-case command costs, median across three guests (milliseconds):

| Split | Reference case | Retained next wall | Retained next GPU | Recompute wall | Recompute GPU |
|---|---|---:|---:|---:|---:|
| 8 | 0 | 4.766 | 1.180 | 37.794 | 34.067 |
| 8 | 1 | 4.156 | 1.174 | 34.665 | 31.148 |
| 8 | 2 | 4.635 | 1.182 | 36.772 | 33.130 |
| 8 | 3 | 4.312 | 1.182 | 37.398 | 34.030 |
| 8 | 4 | 4.438 | 1.175 | 37.316 | 34.020 |
| 8 | 5 | 4.550 | 1.238 | 138.846 | 135.373 |
| 32 | 0 | 4.456 | 1.194 | 65.425 | 62.020 |
| 32 | 1 | 4.411 | 1.211 | 62.731 | 59.091 |
| 32 | 2 | 4.581 | 1.210 | 64.837 | 61.050 |
| 32 | 3 | 4.551 | 1.196 | 65.155 | 61.982 |
| 32 | 4 | 4.358 | 1.205 | 65.433 | 62.023 |
| 32 | 5 | 4.764 | 1.279 | 168.404 | 164.925 |

GPU time comes from the same device `%globaltimer` around DPS execution; command
wall time also includes adapter initialization and host-visible queue completion.
Serial reporting is outside command timing. Across all cases, median next GPU
time is 1.180 ms at split8 / 1.211 ms at split32; recompute GPU time is
34.020 / 61.923 ms. These measure avoided prompt/prefix work. Linux already
passes the identical continuation operation, so that local work reduction is
**retained-KV reuse, not an OS-only optimization**. Recompute commands run after
all resumed requests in the same VM; cache/order effects and the absence of a
full restart benchmark prevent using their ratio as an end-to-end recovery gain.
Warm source whole-request 128/128 remains about 444–445 tok/s, not a new throughput
advance. No C1/SLO/energy claim is made.

## Pins, artifacts and reproduction

Measured receiver commit in [public Linux fork](https://github.com/yunwei37/linux):
`7da29421d7fc2e3fe168e517c47641e91131891d`, based on the prior measured receiver
`fbdace04e`. It adds opt-in `CONFIG_MODELOS_KEXEC_DPS_REQUEST=y`, the request
consumer/ABI, conditional object selection, and the request-specific serial
validation; it does not change NVIDIA sources. Source kernel stays
`9d2e1a00a`, NVIDIA 615.78.08 with the existing keep-shutdown instrumentation.
The normal forwardport is `f6cd885db6f743c57f5034b7c88b039aaa575d21`; public
integration `75d460bb9b2f6c45036c75f008f5e94404ae80e5` preserves newer trim/L1
work and makes the exact measured pin reachable via a tree-preserving merge.
That combined tree was not rebuilt/tested here. Only the exact measured pin
and frozen images are represented by this matrix.

Receiver `bzImage` remains **738,304 bytes**, the same compressed size as the
buddy profile; `vmlinux` is 10,179,672 versus 10,179,568 (+104 file bytes).
This configuration replaces the whole-request test consumer, so these are
profile artifact differences, not the isolated size of request support.
`provenance.json` records exact source/receiver/driver/cubin/weight hashes and
sizes; full resolved configs and compiler/build logs accompany it. The first
real preflight (`split8-1`) passed and is included. All seven executed GPU guests
are retained, with no exclusions. A missing-header preparation compile error was
fixed by restoring the pinned upstream include path before any guest ran; both
preparation and final build logs are retained. Archive/hash verification and
syntax checks are not separate research results.

Prerequisite: the frozen [buddy](../buddy/README.md) and DPS source/root/build
artifacts. Keep the measured source kernel at `build-stock-buddy`, clone/check
out the receiver pin in this lane's `linux-modelos`, and leave other lanes'
trees untouched. `build.sh` derives the source init from the frozen parent root
commit `4475fd0` and reuses its driver/firmware root. It creates a **source-only**
initramfs; the kexec target is loaded without one. GPU compilation is AOT:

```sh
bash serve/gpu-kexec/continuation/build.sh
python3 serve/gpu-kexec/continuation/run.py --split 8 --output /workspaces/kexec/continuation/new-split8-1
# Repeat with unique directories for split8-2/3 and split32-1/2/3.
python3 serve/gpu-kexec/continuation/run.py --split 8 --corrupt-cursor --output /workspaces/kexec/continuation/new-corrupt
python3 serve/gpu-kexec/continuation/analyze.py serve/gpu-kexec/experiments/continuation
```

For a fresh matrix, put exactly those seven new run directories under one
analysis parent. Controllers automatically use `/workspaces/gpu.lock`, release
it between experiments, and stop on vendor0xffff; do not manually pass `--locked`.
Builds use `-j4`. Large images/weights/CUDA source remain outside Git. The analyzer
reparses actual raw arrays against independent reference files, checks each
stage/slot/position/count, reconstructs full requests, and recomputes metrics.
`raw-sha256.json` covers all original archived raw outputs. No host/cluster,
other Pod or host driver binding was changed.

## What this does not establish

This is a planned token-boundary, one-way **GPU data-plane** continuation. It
requires the same physical mappings/VFIO setup, compatible firmware and the
trusted old driver's DMA lifetime discipline. It does not adopt RM's allocation,
free, channels or reset control plane, safely reclaim old GPU-owned buffers,
recover crashes, perform a second kexec in the same VM, or establish native GB10
operation. All seven GPU arenas and old GPU-owned host resources remain pinned/
quarantined until VM exit. The test adapter validates initial request cursors and
advances them to issue work; it is not a general restartable Request ledger and
does not implement cancel/release, streaming acknowledgments, concurrent compute,
network reconnect, exactly-once delivery or the full Rust core contract.

The decisive next C2 integration is the existing real token transport/gateway:
retain request identity and last acknowledged sequence across the planned switch,
resume this qualified backend and measure client-observed pause and correctness,
then compare a compatible same-backend Linux handoff at identical boundaries.
The perf lane's tuned SGLang/vLLM/TRT comparisons remain authoritative for C1;
this supporting result neither changes those baselines nor proves the project's
significant best-performance target. Lifecycle ownership remains a separate
unmet boundary; it is not hidden behind the successful numerical continuation.
