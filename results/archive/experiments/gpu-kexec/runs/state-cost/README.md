# Completion-wait attribution and removal of unused CPU stress workers

The previous ModelOS TCP path's slowdown came from an unintended serving-profile
load, not its retained-state checksum. The GPU image started four bound CPU boot
proof workers, each continuously executing integer arithmetic. Full Linux did not
have that load. Parking those unused workers reduces median remaining-request
delivery from **2.523s to 1.750s (1.442×)** under the same diagnostic policy.
This is a correction to the prototype and its comparison, **not an intrinsic OS
or SOTA speedup**. After correction, ModelOS and the full-Linux same-core control
have almost equal command time: **4.653/4.638ms**.

Nine independent final guests pass **4032 logical reference tokens**, including
**2304 newly generated receiver tokens**, for 54 requests. All 18 intentional
wire replays are deduplicated with no extra GPU work; stale generations reject
before submission. All final physical request checkpoints have identical bytes,
valid checksums, complete output caches, ACKs equal to output budgets and zero
remaining budget. No correctness or checkpoint check is removed for speed.

## Hypothesis, contradiction and revised experiment

[The previous TCP matrix](../tcp/README.md) measured command wall7.377ms on
ModelOS versus4.640ms on full Linux, but lacked decomposition. The initial
hypothesis was that rehashing the entire3368-byte retained request record on
every token and ACK caused the gap. A real initial preflight (`preflight-rejected-
hypothesis/`) contradicted it: median checksum **2.511us**, publish **2.674us**,
completion wait **7.361ms**, GPU timer bracket **1.206ms**, and one positive
`cond_resched()` return per command. Its client and final-byte oracles pass.
The initial planned18-cell checksum/hot-state comparison was stopped before
executing the remaining cells. The unnecessary hot-state change was removed;
normal per-token checksum semantics remain in the accepted implementation.

Inspection of `init/modelos.c` found the actual unmatched workload. Without the
CPU-serving profile, each `modelos_worker()` repeatedly runs65536 integer
iterations and calls `cond_resched()`. The kernel-only GPU profile starts four
such runnable proof workers on four vCPUs. This is useful as an explicit CPU
stress test, but is not model service work and was absent from the Linux control.
It affects this non-CPU-serving kexec profile; this result does not invalidate
unrelated CPU/L1 profiles with actual worker implementations.

The final source parks unused workers interruptibly when
`CONFIG_MODELOS_KEXEC_TCP` is enabled. They still start/bind/report CPL context;
`kthread_stop()` can wake/retire them normally. CPU-serving behavior remains in
its earlier branch and is unchanged. `modelos_kexec_busy_probe` explicitly
reproduces the former stress workload for the causal ablation. No new Kconfig
option or user-facing service parameter is required. The default service no
longer runs an unrelated CPU benchmark.

The revised single matrix has three conditions × three guests:
`modelos-busy` (legacy proof load), `modelos-parked` (fixed default), and full
Linux with exactly the same TCP/GPU consumer. The busy row is a component
ablation, not the main baseline. All final cells defer per-token diagnostics
and keep eager checksums; source weights, original DPS/TMA cubin, source kernel,
preparation/client/protocol, guest resources and image per substrate are fixed.
ModelOS busy/parked use **the identical image**, selected only by the explicit
probe flag. There is no GPU arithmetic, precision, compilation or framework
optimization in this experiment.

## Native observation and correctness

The same real external client from `95ca64e` submits six tokenized prompts,
receives32-prefix outputs, experiences kexec/TCP loss and reconnects by generation
and acknowledged sequence. Five cases finish at64 outputs, one at128. One prefix
ACK is one behind; another connection is dropped after receiving a new token but
before ACK. Actual client IDs concatenate exactly to the independent HF FP32
reference. Each guest has450 wire token receipts for448 logical outputs and
exactly256 new GPU commands, consecutive serials51..306. GPU-owned resources
still remain reserved until VM exit; request completion is not device reclamation.

The server records CPU-store, completion-wait, result/state-publish, checksum,
GPU `%globaltimer` bracket and ACK-checksum times, poll counts and positive
`cond_resched()` returns. This uses the unchanged cubin's existing timer fields.
Additional measurements go to ordinary new-kernel RAM rather than the console.
After all six client responses/completion receipts, native QMP `pmemsave` exports
that immutable buffer and the final physical request checkpoint, then quits.
No experiment-control opcode or client-supplied address is introduced.

`timing.bin` has768 slots indexed by `slot*128+output_sequence`,80 bytes each,
little-endian `<6I7Q>`: valid,ID,sequence,serial,polls,reschedule-returns; then
elapsed,submit,wait,publish,CRC,GPU,ACK nanoseconds. Exactly256 slots are valid.
For every command, submit+wait+publish equals elapsed; the independent parser
checks all indices, serials, positive hardware timers and checksum times. It also
independently recomputes the3368-byte final request checksum and checks every
cached token/cursor/ACK/budget from `requests.bin`. All nine final checkpoints
have the same SHA256. This observes after timing, rather than printing the added
phase data in the measured path.

## Complete results

Tables summarize per-guest values across N=3, not768 dependent commands treated
as independent samples. Client timestamps use the same Workspace monotonic clock;
console lifecycle markers have10ms polling resolution. Definitions and exclusions
are inherited from the prior TCP test: HANDOFF follows all parked/ACKed prefixes
and precedes publication/shutdown. Source preparation, prior prefix computation,
image preloading and text HTTP/TLS/tokenization are excluded. This is recovery
and fixed serial request drain, not offered-load/SLO goodput or production P99.

| Condition | HANDOFF→first new token s | HANDOFF→all six complete s, median(range) | First new token→all complete s |
|---|---:|---:|---:|
| modelos-busy | 0.475 | 2.523 (2.498–2.627) | 2.044 |
| modelos-parked | 0.470 | 1.750 (1.716–1.763) | 1.280 |
| linux | 1.354 | 2.639 (2.493–2.742) | 1.269 |

| Condition | Command ms | Wait ms | GPU timer ms | Token CRC us | ACK CRC us | Positive cond_resched returns/command |
|---|---:|---:|---:|---:|---:|---:|
| modelos-busy | 7.807 | 7.805 | 1.211 | 2.511 | 2.516 | 1 |
| modelos-parked | 4.653 | 4.650 | 1.191 | 2.519 | 2.521 | 0 |
| linux | 4.638 | 4.635 | 1.186 | 2.523 | 2.518 | 0 |

Busy→parked command latency falls **40.4%** (about1.678×); the unchanged GPU
bracket moves only about20us while host completion wait falls about3.15ms.
The positive `cond_resched()` count changes from median1 to0. The only changed
runtime load is the old CPU proof workers, so this identifies prototype scheduler
competition as the material extra cost. A positive return is a scheduling event,
not an independently measured context-switch/off-CPU duration.

Per-token CRC+ACK totals are only about **1.3–1.5ms over all256 commands**;
the six completion checkpoint operations together take about31–45us. They
cannot explain the prior seconds of client drain. The initial metadata hypothesis
is rejected rather than packaged as a speedup. No integrity check is dropped.

With the load removed, ModelOS command time is about **0.33% higher** than full
Linux, and post-first-token drain is **1.280/1.269s**, approximately equal within
this small experiment. Linux remains a successful matched alternative; no
intrinsic OS serving advantage is established. The shorter complete handoff
interval of ModelOS mostly reflects the previously documented boot/network
profile, with verbose/dual-console and reconnect timing confounds still present.
It is not a new claim against best-tuned Linux startup.

Both corrected systems still spend about **4.64ms waiting for a command whose
GPU timer bracket is only1.19ms**. The roughly3.45ms difference includes dispatch,
GPU pre/post-bracket work, memory visibility and completion observation; it must
not be labelled pure CPU overhead. CPU-store timing is only the local stores/
barriers, not end-to-end GPU submission. The next useful experiment is the common
persistent queue/streaming granularity, preserving the chosen math and the same
Linux control, rather than another ring0 or checksum microbenchmark.

## Sources, reproducibility and limits

Measured final Linux fork commit:
`951e219108bc4933be0697efffa40c8f44ffe164`. Preliminary diagnostic pin:
`b5f9fe759` (only eager-verbose actually executed). Normal forwardports
`2c6ba33ca` and `06aab862a`, plus provenance merge
`7a3e068286d1cc3e9ff2cf8b7280be16789c3619`, publish the changes in
[yunwei37/linux](https://github.com/yunwei37/linux/tree/951e219108bc4933be0697efffa40c8f44ffe164).
The combined branch also has newer trim changes and was not separately rebuilt
here; reproduce the exact measured pin/configs for these rows. NVIDIA source,
source-side kernel `9d2e1a00a`, model weights and the qualified continuation
cubin are unchanged. Final ModelOS/Linux bzImages are **984064/13964288 bytes**;
these are complete-profile sizes, not an isolated worker-fix size.

The first hypothesis's complete verbose preflight and its original checker
TypeError receipt are retained. A loop variable shadowed the client dictionary;
renaming it revalidates the unchanged data, without numerical/timing exclusions.
A transient shared-filesystem copy/read stall (`folio_wait_bit_common`) forced
fresh output builds. Delayed launch helpers briefly started two own builders;
both and their own descendants were stopped before any guest, then one clean
build completed. Previous measured images and all other lanes were preserved;
no host/storage repair was attempted. Preparation logs are archived. This is
setup history, not another research result. No executed guest was discarded by
performance; preliminary versus final source/policy revisions are explicit.

Prerequisites: the frozen prior TCP source/root/data and qualified DPS continuation
cubin, exact measured fork tree in this lane's `linux-modelos`, and documented
VFIO Workspace. `build.sh` uses fresh per-profile outputs and appends a native
initramfs override containing only `/init` to the frozen **source-only** initramfs;
its driver/producer/firmware stay unchanged. Only Linux gets a target initramfs.
ModelOS remains CPL0, `pid1_mm=none`, no init/libcuda/userspace. All guests are
16GiB/4vCPU; builds-j4. Every controller locks `/workspaces/gpu.lock`, releases at
exit and stops on vendor0xffff. All10 executed guests (nine final plus preliminary)
exit with vendor0x10de; no own VM is retained. There are no host/cluster changes.

```sh
bash serve/gpu-kexec/state-cost/build.sh
python3 serve/gpu-kexec/state-cost/run.py modelos eager --busy-probe --output /workspaces/kexec/state-cost/new/modelos-busy-1
python3 serve/gpu-kexec/state-cost/run.py modelos eager --output /workspaces/kexec/state-cost/new/modelos-parked-1
python3 serve/gpu-kexec/state-cost/run.py linux eager --output /workspaces/kexec/state-cost/new/linux-1
# Repeat each condition with unique directories for repetitions2/3.
python3 serve/gpu-kexec/state-cost/analyze.py serve/gpu-kexec/experiments/state-cost/matrix
```

For new data, analyze the new parent containing exactly nine run directories;
never pass--locked manually. `provenance.json` records source/image/model hashes,
original result-mtime execution order and configs. `raw-sha256.json` authenticates
all original logs, client events, raw memory captures and preparation failures.
Large source trees/images/weights stay outside Git. The raw source clocks and
profile differences (size/performance compiler flags,HZ/preemption) remain visible;
no significance/energy/isolation or unmeasured generality claim follows.

The planned one-way handoff and volatile client ACK state remain the boundary.
No arbitrary crash durability, second-kexec management operation, cancellation/
GPU resource retirement, RM control-plane adoption or native GB10 result is added.
This step corrects an unfair internal workload and restores a useful comparison;
it does not itself prove the project's target1.3× lead over existing systems.

## Publication recovery and artifact availability (2026-11-02)

The matrix finished before the laptop Tailscale outage. Its raw exports were
already on the Workspace PVC; the interruption delayed report publication, not
GPU execution. Publication resumed with the coordinator's Cloudflare fallback
in the unchanged `ws.sh`. No network, proxy, Tailscale, host or cluster setting
was changed. The shared checkout contained other lanes' dirty work, so this
result is published from a lane-private Git worktree based on `origin/main`.

All 56 original raw files and every image/model/cubin/initramfs artifact in
`provenance.json` were reread and matched against their original hashes; see
[the availability receipt](availability-2026-11-02.json). None was regenerated
or reconstructed following the coordinator's 2026-11-02 deletions. This verifies
this experiment's originals, not availability of every older lane artifact. The
complete build now requires the exact measured source pin and uses the committed
resolved configs rather than mutable earlier build-tree configs.

The 1.442x busy/parked result is not the design acceptance target. Acceptance
requires at least 1.3x the strongest baseline on the same hardware. This matrix
uses the frozen Qwen DPS continuation engine, actual kernel TCP token transport,
FP16 model weights against an FP32 greedy-token oracle, and serial one-token GPU
commands over six retained requests. It is neither the later optimized DPS
740.88 tok/s configuration nor a batch-throughput comparison with SGLang.
