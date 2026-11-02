# Client-visible retained-request recovery over TCP

A real external token-ID client now reconnects after Linux→ModelOS kexec and
finishes the same requests. The complete six-guest matrix (three ModelOS and
three full-Linux successors) delivers **2,688 exact logical tokens** for 36
requests, including **1,536 newly generated receiver tokens**. Each guest has
two intentional retransmissions; all 12 are consistently deduplicated and cause
no extra GPU command. Stale-generation reconnect is rejected before submission.
The full-Linux control also succeeds: live GPU request continuity is not exclusive
to the kernel-only substrate.

In this profile the client-observed handoff pause is median **0.475s** on ModelOS
and **1.355s** on the full-Linux same-core control. These are bounded C2 recovery
observations. Verbose/dual-console boot, different kernel facilities and TCP retry
policy prevent treating that difference as a best-tuned-Linux performance claim.
ModelOS's subsequent GPU-command wall interval is actually higher, and completion
of all remaining requests improves far less than 1.3×. C1/best-performance and
production C2 acceptance remain open.

## Mechanism and external boundary

This reuses the exact [qualified continuation cubin](../continuation/README.md),
with unchanged DPS/TMA math, scheduling, weights and seven-slot 448MiB GPU
allocation. Six 64MiB slots contain the parked requests; the inherited seventh
control slot is unused by the TCP path and remains allocated. No new GPU engine,
precision optimization or JIT is introduced. Preparation uses ordinary Linux and
NVIDIA 615.78.08/libcuda; after ModelOS entry there is no guest userspace, libcuda,
init or target initramfs. The already-running GPU data-plane and mappings survive.
Old RM allocation/free/reset control is not adopted.

The source requalifies four full reference rounds and split controls, then
receives actual prompt IDs from the Workspace client. It serves the first 32
outputs of each of six requests and parks at a checked token boundary. Five
requests have 64 outputs; the sixth is the pinned 128/128 case. This is a bounded
six-request qualification profile, not arbitrary admission or a production HTTP
service. Tokenization/reference construction is outside the guest.

The existing named KHO instance region retains a version-2 request record at
offset 4096: IDs/generations, slots, input/total counts, emitted/acknowledged
counts, KV position, last token, remaining budget and a 128-token output cache
per request. The request record is 3368 bytes; its Linux preparation bundle with
the existing instance header is 3408 bytes. Actual emitted prefixes are copied
from GPU output. Source probes 49/50 are non-mutating GPU acknowledgments. Native
KHO discovery and the previously validated conservative buddy-free transfer keep
all source in-use GPU dependencies reserved while returning only eligible free
pages; there is no repeated 8GiB capacity stress in this experiment.

The successor validates version/checksums, queue reservation, serial/probes, PCI
master and all cursor bounds before starting the listener. Every new token first
completes GPU work, updates the retained KV cursor/budget and caches the result;
only then is it sent. An ACK advances the delivered count independently. On
connection loss, unacknowledged cached results are resent, never regenerated
against an already advanced KV cursor. IDs bind to the declared generation.
All six successful completions have emitted=acked=output total and budget=0
(64/128 as applicable); old GPU allocations are still retained until VM exit.

The external client preserves sequence/identity in ordinary Workspace memory,
checks actual IDs against independent HF FP32 reference files and suppresses
only an identical previously received sequence/token. It deliberately ACKs the
source's last prefix token one behind, then drops one receiver connection after
receiving a new token but before ACK. Both tokens are replayed consistently.
A generation-2 resume against generation 1 must return ESTALE while the GPU serial
is still 50. Exactly **256** new GPU commands per guest have distinct consecutive
serials 51..306, despite 450 received token frames for 448 logical outputs.

### Wire and transport

This extends the existing MOS1 transport from
`serve/gpu-l1/throughput/gateway.py`: a little-endian `<4I>` header
`magic=0x31534f4d, opcode, request_id, value`. HELLO(5) / DONE(17) negotiate
recovery version 2. SUBMIT(1) carries prompt count followed by budget and token
IDs. ACK(6) carries the next acknowledged sequence. RESUME(8) carries the ACK
count followed by generation. TOKEN_SEQ(20) carries the output sequence followed
by one token ID; HANDOFF(21) marks the planned discontinuity; ERROR(18) carries
an errno. See `wire.h` and the client for exact framing. This is a required
recovery extension, not compatibility with the old unsequenced token gateway.

Sockets use TCP_NODELAY. The successor runs the same kernel TCP application in
a kernel thread on both OS profiles, using the existing kernel socket path.
A single virtio-net device is reinitialized with static 10.0.2.15/24 after kexec;
TCP connections are **recreated**, not retained. QEMU restricted user networking
forwards only a random Workspace loopback port to guest port 7373. No public
service, host device binding, Pod or cluster change is made. There is no TLS/text
HTTP frontend in this boundary; the client is the external gateway's token-ID
and acknowledgement side.

## Matched control, complete run and results

The alternative is full Linux with the **identical built-in TCP consumer**, same
cubin, request data, protocol and source preparation. It retains ordinary user
MM/syscalls/drivers and runs a tiny idle BusyBox initramfs. It uses the same
modified KHO/DMA quarantine path; this is not unmodified stock Linux or a fresh
CUDA-context reload. Both successors use the same public source tree with
configuration selecting the substrate. Avoiding a kernel upgrade altogether is
a different, stronger availability option for routine userspace updates; these
numbers do not argue for rebooting a kernel when it is unnecessary.

All six measured guests are 16GiB/4-vCPU KVM/VFIO guests, individually locked
with `/workspaces/gpu.lock` and released after exit. Builds use `-j4`. Source
image, initramfs and cubin hashes match across cells; each receiver image is fixed
for its three repetitions. No numerical or protocol execution failed; all guests
exit with vendor `0x10de`, and no own guest remains running.

| Guest | Client HANDOFF→first new token s | kexec marker→client new token s | HANDOFF→all six complete s | GPU-command wall median ms |
|---|---:|---:|---:|---:|
| linux-1 | 1.355 | 1.339 | 2.869 | 4.640 |
| linux-2 | 1.354 | 1.330 | 2.860 | 4.578 |
| linux-3 | 1.359 | 1.339 | 2.850 | 4.687 |
| modelos-1 | 0.472 | 0.446 | 2.548 | 7.377 |
| modelos-2 | 0.475 | 0.457 | 2.563 | 7.387 |
| modelos-3 | 0.476 | 0.455 | 2.560 | 7.346 |

ModelOS pause range is **0.472–0.476s**, Linux **1.354–1.359s** (N=3 each).
Timing uses one Workspace monotonic clock. Client events have nanosecond timestamps;
console kexec/listener markers are sampled every 10ms and are less precise.
The primary boundary begins when the client receives HANDOFF after all six
prefixes are parked/ACKed, before source publication/shutdown, and ends at its
first correct *new* sequence, not a replay or a kernel READY log. It includes
source publication (10ms file polling), shutdown, receiver boot/reclaim, NIC/TCP
reinitialization, reconnect, the deliberate stale-generation check, cached-token
replay, one GPU token and network delivery. It excludes source preparation,
pre-existing prefix computation, initial admission, image preloading and text
HTTP/TLS/tokenization. Source preloads the target with kexec -l before CUDA setup.

Median console-marker kexec→listener bind is **0.369s / 0.816s**
(ModelOS/Linux); from bind log to client new token is **0.077s / 0.524s**.
Bind is not proof that the interface/client path is ready. These independent
component medians need not sum exactly. Client retry/IP initialization can
amplify a boot difference; no hardware-independent OS speedup is inferred.
This verbose diagnostic profile retains earlyprintk; full Linux also registers
the normal serial console and prints records twice. Boot/console minimization
is not tuned equivalently, so the raw pause ratio is **not** a best-system or
C1 result.

Median command wall time is **7.377ms** on ModelOS versus **4.640ms** on Linux.
This interval includes submission, executor work and completion polling. The
consumer does not record per-command GPU globaltimer values, so this difference
cannot be attributed to GPU arithmetic versus CPU/visibility/polling from these
receipts alone. Token-level diagnostics also cost time. Median completion of
all remaining requests is **2.560s versus 2.860s**: the smaller boot pause is
partly offset by slower subsequent commands and does not reach the project's
1.3× overall target. There is no offered-load, P99 TTFT/ITL, energy or SLO-goodput
claim from this short serial six-request test.

## Preflight corrections and preserved failures

A complete initial ModelOS preflight with the same images passed every token,
ACK and replay check, but had **3.045s** client pause. A connect opened during
reboot then waited a 3s HELLO read timeout after the kernel listener was already
available. That full raw run remains in `preflight-slow-hello/`; it is not pooled
into the matched matrix. Before running the shared comparison, the HELLO deadline
was changed to 100ms for **both** successors, then restored to 3s for steady
receives after a valid HELLO. Connect timeout remains 500ms and retry delay 10ms.
This is an explicit reconnect-policy correction, not a hidden numerical exclusion.

All three Linux clients succeeded, but initial checking reported failures from
console observation. First, the retained boot console and serial driver duplicated
identical kernel records. The analyzer now requires exactly 256 distinct full
GPU record tuples with serials 51..306, accepting only single printing or exactly
double printing for Linux. Second, printk interrupted the idle init's console
marker in repetitions 2/3. Successor `Run /init as init process`, BusyBox task
and marker-prefix evidence demonstrate the user init actually ran. Complete
uninterrupted markers are accepted directly. Original checker-failure JSON files
are preserved beside corrected derived receipts. No GPU rerun or output/timing
oracle change conceals these failures; the same raw client/kernel data are
recomputed. Preparatory missing socket-diagnostic dependencies and -Werror
indentation build failures are also retained in `preparation/`.

## Source/configs and reproduction

Exact measured public Linux commit: `bcf6a28cf9e805f116c5532382362c77d43af78a`.
Normal forwardport `61e600103` and provenance merge
`d00c119b747d310c65dc85223ccc40e0b159d24e` have the **identical Git source tree**
`f32e53747ebfdafd3f1395186b51aec45e33a05e`. See
[yunwei37/linux](https://github.com/yunwei37/linux/tree/bcf6a28cf9e805f116c5532382362c77d43af78a).
NVIDIA source is unchanged by this step; the source-side kernel remains
`9d2e1a00a`. Full artifact hashes, configs, raw receipts and the image audit are
in this directory. Main source changes are one TCP consumer/ABI, its option and
object selection, and allowing the existing DPS receive path on a full Linux
control with KEXEC_HANDOVER+PCI. Normal source boot remains unchanged.

Both receiver configs enable MODELOS_KEXEC_DPS, MODELOS_KEXEC_DPS_REQUEST and
MODELOS_KEXEC_TCP. The kernel-only profile additionally keeps MODELOS_KERNEL_ONLY
and KEXEC_HANDOVER_RECEIVER; full Linux retains outgoing/native KHO and normal MM.
`network.config` adds NET, INET, NETDEVICES/NET_CORE, VIRTIO_NET and IP_PNP to the
previous boot profile. IPv6/netfilter and userspace INET_DIAG are disabled; the
last avoids linking diagnostics against the intentionally removed socket/Netlink
user-facing interfaces. No restored user VM subsystem is needed by ModelOS.

ModelOS bzImage is **979,968 bytes**, Linux **13,968,384**; vmlinux files are
10,342,288 and 50,079,560 bytes. These are complete profile file sizes, not
isolated TCP code costs. Selected ModelOS ELF definitions for execve, syscall
user entry/exit, vm_mmap and handle_mm_fault are absent; kernel_clone remains
for kernel workers. Full Linux retains execve, vm_mmap and handle_mm_fault.
Some function names inline away even on full Linux, so this is a selected-symbol
receipt, not a complete proof of all possible ABI absence. Runtime ModelOS logs
CPL0/pid1_mm=none; the service thread is mm=none on both receivers. Only Linux
gets a target initramfs. The prototype remains C rather than the designed Rust core.

Prerequisites: frozen [continuation](../continuation/README.md) cubin/data and
source artifacts, prior DPS root with the built NVIDIA 615.78.08 driver/firmware,
and the exact source tree in this lane's `/workspaces/kexec/linux-modelos`.
No other lane's tree is changed. On the documented VFIO Workspace:

```sh
bash serve/gpu-kexec/tcp/build.sh
python3 serve/gpu-kexec/tcp/run.py modelos --output /workspaces/kexec/tcp/new-matrix/modelos-1
python3 serve/gpu-kexec/tcp/run.py linux --output /workspaces/kexec/tcp/new-matrix/linux-1
# Repeat each with unique paths for repetitions 2 and 3; controllers lock/release.
python3 serve/gpu-kexec/tcp/analyze.py serve/gpu-kexec/experiments/tcp/matrix
```

For new runs, analyze the new parent containing exactly those six directories.
Never pass --locked manually. Clients are pretokenized as in the existing
external-gateway split. Raw logs/client events/original checker receipts hash-match
`raw-sha256.json`. Large kernels, weights and VM disks remain outside Git.

## Decision and remaining boundary

This supports client-visible planned handoff with bounded sequence recovery on
the selected DPS backend. Full Linux's success narrows any uniqueness claim:
the public retained-request mechanism works with ordinary Linux too. The smaller
kernel has a shorter observed pause in this diagnostic profile, but faster
steady serving or an advantage over tuned Linux/production engines is unproved.
Next priority is to attribute/fix the ModelOS per-token command gap using GPU
and CPU timestamps, then measure the same external path without diagnostic
console effects. The perf lane's current tuned engine baselines remain the C1
reference; no eager/weak competitor replaces them.

State and ACKs are volatile and trusted, with one process-local external client.
No arbitrary kernel crash/power-loss durability, multi-client exactly-once,
request cancellation/resource retirement, repeated kernel switch, native GB10,
RM control-plane adoption or production networking/security is established.
Old GPU-owned allocations and unused control capacity remain retained until VM
exit; completing a Request does not imply its device resources were reclaimed.
