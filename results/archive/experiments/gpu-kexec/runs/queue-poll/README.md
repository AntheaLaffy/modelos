# One polling lane per CTA removes a common retained-DPS bottleneck

The original resident adapter lets all 320 threads in each of 170 CTAs poll a
single mapped host command word. The candidate uses one polling thread per CTA,
then a shared-memory broadcast with block barriers. The Qwen DPS math, scheduling,
FP16 weights, request/KV layout, token transport, recovery and integrity checks
remain unchanged. This is a common GPU command-adapter optimization, **not an
intrinsic OS advantage or a comparison against the strongest serving engine**.

The complete 2 OS × 2 cubin × 3 guest matrix validates **5376 logical reference
token IDs**, including **3072 new receiver outputs** across 72 requests. All 24
intentional replay receipts deduplicate without new GPU work; stale generations
reject before submission. All twelve final physical request snapshots have
identical bytes, valid checksums, complete caches, ACKs equal to total outputs
and zero remaining token budget. GPU resources remain retained until VM exit.

## Question and mechanism

[The prior attribution experiment](../state-cost/README.md) removed unused CPU
stress workers, leaving ModelOS/Linux command time about 4.653/4.638ms versus a
GPU timer bracket about 1.19ms. That negative OS result motivated this test of
the common adapter rather than another OS-only or checksum change. The
[plan](plan.md) admits supporting path attribution, with the same-core Linux
successor as the competing OS and the original cubin as the component ablation.
Success on both OSes would select the adapter and still leave the OS claim open.

The change is isolated to `qwen_dps_resident()`'s outer command loop; all source
before that function remains byte-identical. Thread zero per block retains the
same `ld.acquire.sys.global.u32`; peers wait for its shared serial at a block
barrier. A second block barrier prevents reuse before every lane consumes the
current command. Existing system-release completion stores and grid barriers
remain. No weaker cache/fence mode, runtime compiler, new network operation or
changed cancellation/recovery promise is introduced. [The exact patch](leader.patch)
and both actual cubins are archived. Candidate compilation reports 142 registers,
128 static shared-memory bytes, two barriers, and no spills; dynamic shared memory
stays 81920 bytes and the launch remains 170 × 320, one resident CTA per SM.

This reduces polling participants; it does **not** prove a 320x PCIe transaction
reduction. CUDA coalesces requests within a warp. The intervention includes
leader election, shared broadcast and block barriers; no hardware transaction
counter separates their costs. See NVIDIA's [SIMT/coalescing guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)
and [PTX memory model](https://docs.nvidia.com/cuda/parallel-thread-execution/).

## Complete measured comparison

Each cell is a median of three independent guests. Command entries include the
range of the three per-guest medians; commands within one guest are dependent,
not thousands of independent repetitions. Client time uses the same external
monotonic clock. Source-side preparation, weights/cubin loading, prior prefix
work and target image preloading precede HANDOFF and are excluded. HANDOFF
follows all parked prefixes/ACKs; end is the last of six completed responses.
The first-new-token-to-completion interval isolates the drain from the different
boot/reconnect profiles; it is still a closed-loop serial workload, not offered-
load/SLO goodput. Within-stream ITL excludes duplicate receipts and inter-request
gaps; its median is not a P99 claim.

| Condition | Command ms, median (range) | GPU bracket ms | HANDOFF→all complete s | First new token→all complete s | Within-stream median ITL ms |
|---|---:|---:|---:|---:|---:|
| modelos-original | 4.604 (4.582–4.677) | 1.189 | 1.736 | 1.268 | 4.888 |
| modelos-leader | 1.577 (1.565–1.579) | 1.187 | 0.936 | 0.471 | 1.747 |
| linux-original | 4.610 (4.510–4.680) | 1.193 | 2.546 | 1.264 | 4.895 |
| linux-leader | 1.565 (1.558–1.579) | 1.175 | 1.793 | 0.445 | 1.675 |

Original→leader ratios on ModelOS: command **2.920x**,
full remaining delivery **1.855x**,
post-first-token drain **2.691x**.
On Linux the same ratios are **2.946x**,
**1.420x** and
**2.840x**. The full-Linux candidate
engages the same optimization and is the successful same-engine control; a
common adapter win cannot be attributed to removing process/syscall abstractions.
With the candidate, ModelOS/Linux commands are 1.577/1.565ms and post-first-token drain is
0.471/0.445s. ModelOS is
0.76% slower for command time and 5.92% slower for this drain; no OS advantage is established.

The hardware bracket does not include every GPU operation, host visibility or
completion observation. Consequently wall-minus-bracket is not pure CPU cost.
The source-level causal intervention and external improvements identify the
adapter as a material bottleneck; they do not independently count memory
transactions or locate every remaining microsecond. Different full-kernel
compiler/HZ/preemption/boot profiles and the shared host also remain limits.

## Fixed correctness and observation repair

Every accepted guest has 448 logical IDs (five 64-output requests and one 128-
output request), 450 wire token receipts and exactly 256 new GPU commands with
serials 51..306. Prefixes have 32 outputs each. The existing external client
compares actual IDs with independent HF CPU/FP32 greedy reference sequences,
drops a connection after output before ACK, reconnects, and rejects a stale
generation at serial50. Native post-completion QMP exports the same 768 × 80-byte
timing buffer and 3368-byte request checkpoint. The unchanged prior oracle
checks all sequence/cursor/cache/ACK/budget/checksum bytes and no recomputation.
The source producer also runs full and split/continuation controls before kexec.

| Request | Prompt IDs | Total output IDs | Retained prefix IDs | New receiver IDs |
|---|---:|---:|---:|---:|
| 1 | 26 | 64 | 32 | 32 |
| 2 | 23 | 64 | 32 | 32 |
| 3 | 25 | 64 | 32 | 32 |
| 4 | 26 | 64 | 32 | 32 |
| 5 | 26 | 64 | 32 | 32 |
| 6 | 128 | 128 | 32 | 96 |

The six fixed prompts are the existing qualification suite, not a production arrival trace.

ModelOS receipts require CPL0, `pid1_mm=none`, no successor /init execution;
its successor has no initramfs or libcuda. Linux receipts require real successor
/init execution. Both execute the same in-kernel TCP consumer after handoff;
Linux userspace is an idle init, not a second model-serving framework.

Two initial candidate ModelOS guests passed. The next original-cubin Linux
guest passed the actual client, but the fixed observer rejected its absent idle-
init stdout marker. Its log records successor /init and BusyBox execution. The
full original failure receipt and all three pre-repair guests are retained in
[pre-repair-matrix/](pre-repair-matrix); they are excluded from accepted timing,
not relabeled successful or filtered by speed. Matrix execution stopped there.

The repair redirects the same `/bin/busybox echo KEXEC_TCP_LINUX_INIT` to native
`/dev/kmsg`, with its node created offline in the tiny existing Linux target
initramfs. The idle loop and kernel/consumer images remain unchanged. The source
initramfs is identical. A separate 512MiB/2vCPU **no-GPU setup guest** verifies
the marker and is terminated after observing it; that is not research evidence. The complete twelve-cell matrix was
then rerun, starting with Linux-original-3 and shuffling the remaining eleven by
seed20261102. No pre/post-repair timing is pooled. The candidate cubin hash is
identical before/after repair. All fixed oracles and timeouts remain unchanged.

## Pins and reproduction

Measured receiver Linux source: `951e219108bc4933be0697efffa40c8f44ffe164`, already
published by the previous step in the public fork. This step needs no Linux or
NVIDIA source change. Source Linux is `9d2e1a00ad851a756422c854b4ddda6708adaf3d`,
full NVIDIA preparation stack 615.78.08 in the frozen source initramfs. Resolved
receiver configs and hashes are in the [previous provenance](../state-cost/provenance.json).
The exact original cubin SHA256 is `f5f4e06fe26376d9931ceeac1608d27d0ce523e3fbec993c6716c4c0ca255988`;
the candidate is `654e9e32e65d3023e086291ed2177d4b68231d95daef2bfbaf1675eb8f1549e7`. These are the actual test bytes,
not regenerated replacements. The only regenerated prerequisite is the repaired
Linux target initramfs, explicitly identified by SHA256
`eb0debcd98195803b3f71175075a035bf26ab23cf1ad1c5d20cd1fa5df7e66bb`. It is not presented as the previous
original initramfs. All original input images, model and cubin stay intact.

This uses the frozen Qwen DPS continuation engine with FP16 weights, kernel TCP
and one-token GPU commands across six serially serviced retained requests. It
is neither the later 740.88 tok/s optimized prefill configuration nor a
batch-throughput comparison with SGLang. The current target is >=2x SGLang (quote56) and >=1.3x the
strongest baseline on the same hardware; this result does not meet those goals.
It also does not complete RM control-plane adoption, GPU retirement, arbitrary
crash durability, native GB10, training, P99/SLO/energy or production acceptance.

Prerequisites are the prior state-cost frozen images and continuation source/
headers, recorded CUDA toolchain, model/data and VFIO Workspace. Build verifies
the previous exact source/cubin/receiver hashes, compiles the isolated adapter,
creates its own data disk and a common target disk, and preserves the originals.
No upstream math/header licensing text is changed. Code is [queue-poll/](../../../../../../experiments/gpu-kexec/queue-poll).

```sh
python3 serve/gpu-kexec/queue-poll/build.py
python3 serve/gpu-kexec/queue-poll/run.py linux eager --variant original --output /workspaces/kexec/queue-poll/matrix/linux-original-3
python3 serve/gpu-kexec/queue-poll/matrix.py
python3 serve/gpu-kexec/queue-poll/analyze.py /workspaces/kexec/queue-poll/matrix
python3 serve/gpu-kexec/queue-poll/export.py
```

Use a fresh matrix directory (or preserve a previous run under a different name)
and never pass internal `--locked` manually. Every GPU guest acquires and releases
`flock /workspaces/gpu.lock`, is 16GiB/4vCPU, and checks the host vendor before/
after exit. All fifteen GPU guests, including the three pre-repair attempts,
exit with vendor0x10de. No own guest remains, no host/cluster/device binding or
network setting was changed, and no other lane's files were modified.
[Raw hashes](raw-sha256.json), compiler/build receipts, original/candidate cubins,
headers hashes, exact commands, run order, logs, native captures and analysis
are archived together. Publication uses a lane-private Git worktree; protected
operator/design files remain untouched.
