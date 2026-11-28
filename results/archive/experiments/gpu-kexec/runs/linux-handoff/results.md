# Matched Linux kernel handoff and the root-packaging control

Full Linux and kernel-only ModelOS both resume actual GPU-generated
Qwen3-0.6B KV/cursor state after normal NVIDIA shutdown and kernel replacement.
The Linux profile with the lowest observed median at the 8-output checkpoint is
**Linux, tiny bootstrap / block root**, median **8.167 s**, versus ModelOS
**6.030 s**: a **1.354x** pause ratio for these profiles.
This is a C2 compatibility/recovery comparison, not C1 serving-goodput or a
best-in-class OS claim. Linux also retains state without prefix replay.

## Method and results

The [plan](plan.md) records the initial comparison and one baseline-strength
revision. The original full RAM-root Linux versus ModelOS matrix contains
12 guests: emitted 8/32, two targets and three alternating repetitions. After
observing significant initramfs unpack work, three Linux block-root guests
were added at emitted 8. These use a tiny BusyBox bootstrap and the same
driver, firmware, libraries and receiver, loaded from read-only ext4. The lower observed Linux median is used for comparison, with all rows kept.
The first valid GPU preflight counts as repetition 1. No old timing rows or
excluded positive failures enter this matrix.

| Receiver | Outputs before handoff | Full pause median [min,max], s | n |
| --- | ---: | ---: | ---: |
| Linux, full RAM root | 8 | 8.242 [8.147, 8.256] | 3 |
| Linux, tiny bootstrap / block root | 8 | 8.167 [7.463, 9.275] | 3 |
| ModelOS | 8 | 6.030 [6.029, 6.143] | 3 |
| Linux, full RAM root | 32 | 8.141 [8.140, 8.279] | 3 |
| ModelOS | 32 | 6.138 [6.138, 6.234] | 3 |

All 15 positive guests pass eight exact continuation tokens (120 checks),
every old producer prefix token, KHO/state identity and clean release.
All exits leave vendor 0x10de and vfio-pci bindings. ModelOS remains CPL 0,
mm=none, PID1 mm=none, with no user init or initramfs. Linux's actual init
execution and the block-root switch are checked separately.

Pause is host-monotonic QUIESCE_BEGIN to first correct new console token:
GPU stop/export, old context release, publication, normal shutdown, kexec,
new kernel/driver/GSP initialization, checks, new resources/copies and one
new step. Immutable images/model and kexec load precede the old request.
Console polling is 100 ms; gateway reconnection/delivery is unmeasured. The
host clock defines the comparison. Receiver-relative clocks diagnose phases
and need not share a zero between images. 0/6 ModelOS samples meet 5 s.

The one-bit damaged-state control uses the original RAM-root Linux profile.
It rejects state-fnv before receiver cuInit or any successor request token.
Its false pass field is expected; it is separate from positive timings.
The exact same client validator is used by the block-root profile. See
[all samples, hashes and excerpts](results/README.md).

## State and execution boundary

Both full Linux sides use 6.18.57 and source-built NVIDIA 615.78.08, with the
existing shutdown instrumentation and keep_gpu=0. Linux boots directly into
BusyBox, without distro services. A guest-only module exposes named KHO RAM
read-only. The CUDA client loads the cubin from preserved memory, allocates
new GPU resources, zeroes/copies the arena, executes eight steps and releases
its context. No model files or prefix recomputation are needed after handoff.
Linux userspace is only a comparison, never a ModelOS helper.

The unchanged 1280 MiB model/code region contains 1,192,235,008 bytes of BF16
weights and 94,208 bytes of cubin. A 64 MiB request region contains a 4096-byte
versioned header and 58,782,728-byte pointer-free FP32 state, capacity 256.
Layout, model/code identity, full header/state FNV, history, cursor and next
input are validated. Position is 33/57 after 8/32 emitted outputs; new outputs
are reference indices 8..15 or 32..39. Both targets execute eight successor
steps, not 41/65 prefix-replay steps. New allocations are zeroed before copy.
Old GPU VA is diagnostic; no old context, live GSP, queue or mapping is
imported. This is K1 data reconstruction, not K2 adoption.

The ModelOS receiver and model disk are byte-for-byte reused from request-state.
The stronger Linux profile keeps the original producer initramfs; only the
successor's bootstrap/root packaging changes. It uses a roughly 1.1 MiB initrd
instead of the roughly 162 MiB compressed full root, then mounts the immutable
block root. Model and KV still come from KHO, not that filesystem.

## Attribution and limits

Median observed initramfs-unpack interval is 0.788 s for the
full RAM root and 0.012 s for the tiny bootstrap. These are
Linux kernel log intervals; they overlap other initialization and are not
an additive explanation of every pause delta.
File loading/cache costs can replace unpacking costs. The Linux medians
differ by only 0.075 s, below the 100 ms polling interval, with overlapping
ranges. The block-root samples span 7.463–9.275 s. There is no established
total-pause improvement from changing root packaging in this small sample.
This is why boot/root
packaging is tested rather than attributing the original ratio to ring 0.
The same cubin and exact continuation rule out different arithmetic. The
submission-to-first-completion interval remains around one second on this
slow correctness backend; most receiver differences precede weights/state
readiness. Combined kernel/config, firmware/module and frontend paths differ.
This does not isolate process/VM abstraction cost from those choices.

Both Linux configurations are runnable alternatives, not fully tuned best
Linux. Built-in firmware/driver, uncompressed bootstrap, CPU affinity and
parallel validation/init remain further candidates. Three repetitions and
one prompt do not establish P99, confidence bounds, long-context scaling,
failure recovery under load or production goodput. No C1 OS advantage is
inferred from a C2 pause ratio, nor from the old 39/66 s replay ablation.
Every ModelOS sample here still misses the 5 s console-pause target; real
gateway recovery could be slower. C2 live-context adoption remains the earlier
WPR2 negative; this result does not complete that property.

Operator quote48 was added during this frozen matrix: handwritten kernels
are functional/size controls; performance work should use a qualified mature
framework. The [megakernel lane](../../../../../../docs/megakernel/README.md), commit
8b6bc40, selects DPS for the native port. These one-CTA numbers remain a
functional recovery control, not a qualified fast execution engine. Next K1
integration should use the selected framework's versioned KV exporter/importer
on both sides once its kernel-only port is accepted. A short arena copy alone
cannot remove seconds of receiver initialization. Parallel validation/device
initialization and equivalent Linux boot tuning remain attribution controls.

## Reproduction and self-review

Provision the [request-state prerequisites](../request-state/results.md):
the frozen model disk/target, pinned full Linux/NVIDIA, guest root and build
tools. In a fresh KEXEC_LINUX_DIR:

```sh
export KEXEC_LINUX_DIR=/workspaces/kexec/linux-handoff
bash serve/gpu-kexec/linux-handoff.sh build
bash serve/gpu-kexec/linux-handoff.sh run
bash serve/gpu-kexec/diskroot.sh build
bash serve/gpu-kexec/diskroot.sh run 1
# Continue only after the first real GPU restore passes:
bash serve/gpu-kexec/diskroot.sh run 2
bash serve/gpu-kexec/diskroot.sh run 3
python3 serve/gpu-kexec/analyze-linux.py "$KEXEC_LINUX_DIR"
```

Builds use at most four jobs. GPU guests use 16 GiB/four vCPUs, each under
flock /workspaces/gpu.lock and release after exit/vendor inspection. No host,
binding or cluster changes occur. No FLR-wrapper call is observed; that is the
scope of reset instrumentation. The plan records the switch from a serial
controller to individually queued guests; actual UTC starts are retained.
GPU queue waiting is outside each guest timing. No GPU workload is interrupted.

No Linux/NVIDIA source change is required this round: ModelOS remains exact
public effd7a945 plus driver 3751c479; stock Linux 2ff600d and NVIDIA 1a82fbfd
with shutdown patch 84953c21 form the full stack. The guest-only module/client
and bootstrap live in serve/gpu-kexec. The manifest records full pins/configs,
image/code/data hashes and source hashes. Large bytes and all raw logs stay
under /workspaces/kexec/linux-handoff. A no-VFIO CPU bootstrap check only
confirmed switch_root and expected no-GPU module failure; it is setup evidence.

Run status: valid for 15 positive guests plus the specified corruption control.
Tested hypothesis: ModelOS has a shorter observed pause in these profiles;
this does not establish an OS-abstraction cause or a production advantage.
Research value: supporting. Paper impact: a matched C2 alternative and an
explicit root-packaging discriminator, not a C1 or whole-thesis verdict.
Both Linux profiles engage real retention and kernel replacement rather than
being forced to recompute. Unmeasured tuning prevents a general OS superiority
claim. No independent reviewer is claimed because the brief forbids agents.

coordinator-only status updates proposed: replace obsolete receiver-link blockers
in design sections 8.2/9.2/13/D2 with source-bound K1/KV results and the K2
negative. Preserve the separation of retained data, reconstructed execution
and live-context adoption; do not promote this comparison to C1.
