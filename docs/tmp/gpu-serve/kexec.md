# Linux to ModelOS through kexec and KHO

KHO carries real GPU-generated Qwen3-0.6B KV/cursor state between Linux
6.18.57 and kernel-only ModelOS. The matched kernel-replacement comparison
now has 15 positive guests with 120 exact continuation tokens, plus a checked
corrupted-state rejection. Both Linux and ModelOS retain KV without prefix
replay. ModelOS's complete console-pause medians are 6.030/6.138 s; every
sample still misses the 5 s target. The measured receiver-profile advantage
does not establish a C1 serving-goodput or pure OS-abstraction advantage.
K2 remains the earlier source-bound live-WPR2 rejection, not a claim that
GPU-context adoption is impossible.

These are bounded experiments in `yunwei356/modelos-vfio`, not a deployed
service. Every GPU guest holds `/workspaces/gpu.lock` for its entire lifetime,
uses 16 GiB and four vCPUs, and releases the lock after exit/vendor inspection.
No host driver binding, host reset or cluster setting is changed. The four
passed-through PCI functions remain bound to vfio-pci. Completed runs leave
the GPU vendor readable as `0x10de`.

<a id="versions-and-mechanism"></a>

## Source and build provenance

| Component | Pin / purpose |
| --- | --- |
| Both Linux versions | 6.18.57 |
| Full Linux producer | stable `2ff600d29ee478d0a8d46ef8a58afb5e038fe692` |
| Receiver-only KHO | Linux fork `ce804470d1510fce093fb1b49f03b99adaa0f26c` |
| Optional acceptance workload | Linux fork `000452e11`, then `1761a80dcc7c9bbe21c6e4cb64bee241fb98ad95` |
| Successor direct RM adapter | NVIDIA fork `3751c47901dccc668830e38f8970c06788a4e314` |
| Full producer NVIDIA/UVM | upstream 615.78.08, `1a82fbfda8f321b056eb3568850f9316c5e465c5` |
| Producer shutdown instrumentation | NVIDIA fork `84953c21eafc8daa24fa341caa9627a98789aaaf`, applied as a small patch to that full upstream source |

Kernel changes are in [yunwei37/linux, modelos/v6.18.57](https://github.com/yunwei37/linux/tree/modelos/v6.18.57).
Driver changes are in [yunwei37/open-gpu-kernel-modules, modelos/615.78.08](https://github.com/yunwei37/open-gpu-kernel-modules/tree/modelos/615.78.08).
The two Linux test commits add an opt-in `CONFIG_MODELOS_KEXEC_TEST` workload,
the payload ABI/validator, first-token boundary and cold/KHO source diagnostic.
It defaults off; the ordinary L1 five-prompt workload remains selected when
the test is off. The driver commit adds the producer-only `modelos_keep_gpu`
parameter, shutdown markers and an FLR-wrapper marker under `CONFIG_KEXEC_CORE`.
It defaults false. No user-facing driver layer is restored in the successor.

The successor reuses the L1 lane's symbolic resource interpreter and persistent
Qwen cubin, without modifying L1's paths. Sources/build outputs are private to
`/workspaces/kexec/`. Full logs and binaries stay there; bounded evidence is
committed under [`serve/gpu-kexec/results/`](../../results/archive/experiments/gpu-kexec/results).
Resolved [producer](../../experiments/gpu-kexec/configs/stock-producer.config) and
[receiver](../../experiments/gpu-kexec/configs/gpu-receiver.config) configs are included.

<a id="required-trim-lane-integration-before-k1k2"></a>
<a id="2026-11-01-receiver-link-and-stock-to-modelos-ram-acceptance"></a>

## Receiver link and size

The original full KHO selection pulled outgoing `KEXEC_FILE`, CMA/migration,
debugfs/VFS and removed process-MM roots. Missing symbols included `rmap_walk`,
`rmap_walk_locked`, `page_vma_mapped_walk`, `__put_anon_vma`,
`folio_add_anon_rmap_ptes`, `folio_add_file_rmap_ptes`, `lru_add_drain`,
`folio_unlock`, `_copy_from_user`, `vmlinux_build_id` and `init_vmlinux_build_id`.
The [historical failed build](../../results/archive/experiments/gpu-kexec/results/modelos-build-result.json)
retains the complete list. Restoring whole MM files pulled further page-cache
and VFS dependencies and was abandoned.

`CONFIG_KEXEC_HANDOVER_RECEIVER=y` keeps incoming FDT/preserved-page restoration
and named-region revival, while omitting outgoing serialization/file loading
and CMA. It links without restoring process VM, reverse mapping or LRU.
The exact [receiver fragment](../../experiments/gpu-kexec/receiver.config) uses:

```text
KEXEC_HANDOVER=y KEXEC_HANDOVER_RECEIVER=y
KEXEC=n KEXEC_FILE=n CRASH_DUMP=n CRASH_HOTPLUG=n
KEXEC_HANDOVER_DEBUG=n KEXEC_HANDOVER_DEBUGFS=n DEBUG_FS=n
CMA=n MIGRATION=n MEMORY_ISOLATION=n DEFERRED_STRUCT_PAGE_INIT=n
```

The baseline already has `RELOCATABLE=y` and dead-code elimination. Kconfig
also selects LIBFDT and memblock's KHO scratch support. The optional acceptance
workload is separate from the receiver feature.

The same-compiler CPU-profile comparison, repeated on the published source,
measured bzImage
721,920 → 726,016 bytes (**+4,096 bytes**), text +3,819 and data +1,084 bytes,
with unchanged BSS. This includes a small RAM-check initcall and is not the
cost of the GPU driver/firmware. The [public-source size/config/RAM result](../../results/archive/experiments/gpu-kexec/results/public-receiver-20261101/result.json)
and [console excerpt](../../results/archive/experiments/gpu-kexec/results/public-receiver-20261101/boot-excerpt.log)
repeat the [initial result](../../results/archive/experiments/gpu-kexec/results/receiver-20261101/result.json). A public-source reproduction again boots
stock Linux → ModelOS, reports `kho_boot=1`, checks all 2,097,152 bytes at
physical `0x17ba00000` (FNV32 `6f9c9dc5`), and reaches CPL 0, PID-1 `mm=none`
and four workers. An idling kernel-only guest is deliberately stopped by its
own test harness.

The option set, size result, public commit IDs and K1/K2 findings were sent
to the trim Workspace's `/workspaces/logs/kexec-trim-handoff-20261101.md` and
read back. File delivery is verified; consumption by its running agent is
unverified because hot message transport is unavailable.

## What KHO carries in 6.18.57

The authority is the [versioned KHO source](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/tree/include/linux/kexec_handover.h?h=v6.18.57),
not the moving latest documentation. This version uses
`kho_add_subtree(struct kho_serialization *, const char *, void *)` and
`kho_retrieve_subtree(const char *, phys_addr_t *)`. The FDT ABI is `kho-v1`.
KHO preserves registered physical pages/folios/vmalloc backing pages and
subsystem metadata. It does not reconstruct arbitrary C graphs, repair old
kernel pointers or inherit old CPU page tables.

Both kernels enable KHO and boot with `kho=on`. The full producer finalizes
`/sys/kernel/debug/kho/out/finalize` **before** `kexec -s -l`. The first RAM
attempt omitted finalization and booted with `kho_boot=0`; it is rejected.
The warm RAM check now fails if it is not an actual KHO boot, preventing a
false pass from rewriting the expected pattern.

The memblock participant registers `reserve_mem=1280M:2M:modelos-image`.
The successor calls `reserve_mem_find_by_name("modelos-image", ...)`; KHO
revives the name and physical range from memblock's subtree. The measured
warm physical base is `0x41fc00000`. It contains:

| Item | Layout / check |
| --- | --- |
| Flat BF16 Qwen3-0.6B weights | Offset 0, 1,192,235,008 bytes; includes the CPU engine's model header |
| Offline sm_120 `qwen.cubin` | Offset 1,193,279,488 (2-MiB aligned), 94,208 bytes |
| `Q3KHO001` manifest | First 64 bytes of the reservation's last 4-KiB page |
| Weight integrity | SHA256 `15f274d4434191168c6f15fa249181aec8691cec378ae066e9e8843a9b171efb`; FNV32 `4f3d5733` |
| Cubin integrity | SHA256 `bcab0f48252e3bf3750ce6b078da8cf7c741622f078490265d56d9e772e3fef4`; FNV32 `54dea11a` |

The little-endian manifest has `magic[8]`, three u64 fields (weight length,
cubin offset, cubin length), six u32 fields (both FNV checksums, old client,
device, subdevice, mode), and a diagnostic u64 producer TSC. Modes are 0 cold,
1 normal shutdown and 2 skipped NVIDIA shutdown. The receiver validates
lengths and **all payload bytes**, then takes `.text.qwen_persistent`
(76,032 bytes) from the preserved cubin. Constant/resource metadata, 55-register
and 1,028-byte shared-memory requirements are compiled in. This is a trusted
offline image ABI, not a general CUDA ELF linker. A future runtime should use
a versioned cryptographic image/firmware identity contract.

<a id="2026-11-01-k1-gpu-bring-up-and-checked-first-token"></a>

## K1: close context, shut down, initialize again

The full producer loads NVIDIA/UVM built from source and runs `smoke.cubin`;
all 32 outputs must equal `3*i+7`. It then releases the CUDA context normally,
copies real weights/cubin from a read-only guest artifact disk into the KHO
range, finalizes KHO and invokes kexec. NVIDIA's ordinary shutdown callback
runs with `keep=0`. The successor has a built-in modified driver and firmware,
no init process, no initramfs, no filesystem, no libcuda and no CPU decoder.
Its fresh RM boots GSP, builds fresh resources and launches one persistent GPU
CTA. That launch processes the 26 prompt tokens and produces checked token
59039 from the CPU reference's first case. The console confirms CPL 0 and
`mm=none` at the token boundary and kernel-only worker entry.

A preliminary [passing K1](../../results/archive/experiments/gpu-kexec/results/gpu-k1-20261101/k1-result.json)
took 30.548 seconds from `KEXEC_EXEC_BEGIN` to the first token. Its weights-ready
and token kernel timestamps were 4.005 and 29.795 seconds. The producer's FLR
wrapper was not called; the scripts request no PCI reset. This establishes
successful reinitialization without a requested bus reset or an observed
producer FLR-wrapper call. It is not a hardware trace of every reset signal
or an assertion about firmware-internal resets.

An [earlier normal-shutdown attempt with a live context](../../results/archive/experiments/gpu-kexec/results/gpu-k1-20261101/k1-held-context-result.json)
failed at the same WPR2 guard as K2. Explicit context release before normal
shutdown is part of the passing K1 recipe.

<a id="2026-11-01-k2-precise-negative-result"></a>

## K2: live GSP and context, precise failure

The producer retains the checked smoke context. The LD_PRELOAD diagnostic
records successful root/device allocations and uses a read-only RM class
query to validate the old namespace: `root=c1d0000e`, `device=5c000002`,
122 supported classes, status zero. Its shutdown callback prints `keep=1`
and `KEXEC_NVIDIA_SHUTDOWN_SKIP`, returning before NVIDIA remove/shutdown and
bus-master clearing. Generic kernel PCI/IRQ/device shutdown is not bypassed.

The [final K2 result](../../results/archive/experiments/gpu-kexec/results/named-ram-gpu-20261101/k2-result.json)
and [excerpt](../../results/archive/experiments/gpu-kexec/results/named-ram-gpu-20261101/k2-excerpt.log)
repeat the [prototype result](../../results/archive/experiments/gpu-kexec/results/gpu-k2-20261101/result.json)
and show KHO payload validation succeeding in the successor. The failure precedes
old-context adoption in `_kgspBootGspRm()`, NVIDIA 615.78.08
`src/nvidia/src/kernel/gpu/gsp/kernel_gsp.c:5438–5450`:

```text
kgspIsWpr2Up_HAL() && !PDB_PROP_GPU_PREINITIALIZED_WPR_REGION
unexpected WPR2 already up, cannot proceed with booting GSP
return NV_ERR_INVALID_STATE;  // 0x40
RmInitAdapter failed! (0x62:0x40:2130)
PCI probe ret=-5
```

The later printed `0x26` is the probe's initialized `NV_ERR_INVALID_DEVICE`
fallback after opening the failed device. It is **not** the return of a
control call with an old handle: that instrumented query is never reached.
No first-token timing exists for K2. We did not force the preinitialized-WPR
property or bypass the guard without the state its path requires.

KHO carried the named RAM/FDT range, weights, cubin, manifest, diagnostic RM
identifiers and TSC. It did **not** carry RM object graphs/locks, GSP RPC queue
RAM and DMA addresses/head/tail/sequence state, GPU VA/channel/USERD/GPFIFO
state, IRQ ownership or an NVIDIA resume/import contract. Skipping shutdown
also does not protect those old driver allocations from the new allocator.
A real adoption implementation needs a driver-owned ABI for their lifetimes,
DMA/IOMMU mappings, transport reconnect and firmware identity, then a matching
RM attach entry. Numeric handles alone do not supply this. K1 is the working
handover route; K2 is a specific, reproducible unsupported-state boundary.

<a id="results"></a>

<a id="timing-and-evidence"></a>

## Historical timing before the cache fix

The original [cold run](../../results/archive/experiments/gpu-kexec/results/gpu-k1-20261101/cold-result.json)
used `memmap=$` and a slightly earlier target binary, so its 82.893 seconds
must not be presented as a controlled comparison with the 30.548-second K1.
A final series uses the **same target image**, same model/cubin, same PCI
topology and full checksum validation on both paths. Cold uses a named
`reserve_mem=1280M:4G:modelos-image` range at physical `0x400000000` filled by
QEMU loader devices, and reports `kho_boot=0`; warm revives named RAM through
KHO and reports `kho_boot=1`. Neither path uses the old ioremap weight source.

The [final cold result](../../results/archive/experiments/gpu-kexec/results/named-ram-gpu-20261101/cold-result.json),
[final K1 result](../../results/archive/experiments/gpu-kexec/results/named-ram-gpu-20261101/k1-result.json)
and [artifact manifest](../../results/archive/experiments/gpu-kexec/results/named-ram-gpu-20261101/artifacts.json)
use target SHA256 `84866807e33d35111b16d0f51b439551f5638838d508c81645d74740cf191737` on both paths.

| Observation | Direct cold guest | K1 after normal shutdown |
| --- | ---: | ---: |
| Correct first token | 59039 | 59039 |
| Host first-token seconds | 85.322 | 30.428 |
| Target weights-ready timestamp | 56.163 s | 3.990 s |
| Target first-token timestamp | 82.030 s | 29.751 s |

K1's weights-ready and cubin submission markers are both observed at
4.720 seconds after the pre-kexec marker; the later checked token establishes
actual execution. This is the measured time to a submitted runnable cubin,
not a separately instrumented GSP-only initialization time.

The driver's `RM/PCI ready` message is a **registration log**, also printed
after K2's failed PCI probe. The raw JSON field `rm_ready_seconds` retains
that legacy name; it must not be interpreted as successful GPU readiness.
The K1/GPU acceptance uses successful resource setup, submission and the
checked token instead.

Cold timing starts at QEMU spawn and includes firmware/QEMU image loading;
kexec timing starts at the producer's immediately pre-`kexec -e` marker and
excludes Linux boot, model preparation and context setup. Host marker polling
has 100-ms resolution. Kernel timestamps are relative to each target boot.
These are single functional observations with different prior GPU/CPU state,
not a performance claim or cold power-cycle benchmark. That uncorrected cold path spent about 52 seconds moving weights despite
matching named-RAM/direct-map sources. The cache-state experiment below
resolves this discrepancy; these historical numbers are not a valid
performance-advantage comparison.

## Reproduction

Prerequisites: Linux build toolchains (GCC 14, Clang/LLD 19), make, flex,
bison, bc, OpenSSL/libelf headers, cpio/gzip, static BusyBox, kexec-tools,
e2fsprogs, Python, QEMU/KVM/OVMF, the NVIDIA 615.78.08 firmware/full reference
libraries under `/workspaces/downloads/nvidia-615.78.08`, and the L1 lane's
offline ptxas plus downloaded Qwen weights. CUDA user libraries are used only
in the full Linux reference guest. No module or kernel is installed on the
Workspace's running kernel.

```sh
# Dedicated kexec trees: existing checkouts must match the pins; no reset/stash.
bash serve/gpu-kexec/build.sh stock
bash serve/gpu-kexec/build.sh modelos
bash serve/gpu-kexec/ram-test.sh modelos     # CPU only, no GPU lock
bash serve/gpu-kexec/build-gpu.sh            # offline cubin in /workspaces/kexec
bash serve/gpu-kexec/build-producer.sh       # full guest driver + producer.ko
bash serve/gpu-kexec/pack-gpu.sh             # guest initramfs and read-only artifact disk
flock /workspaces/gpu.lock python3 serve/gpu-kexec/run-gpu.py cold
flock /workspaces/gpu.lock python3 serve/gpu-kexec/run-gpu.py k1
flock /workspaces/gpu.lock python3 serve/gpu-kexec/run-gpu.py k2  # expected negative
```

The stock-to-stock RAM prerequisite remains available as `ram-test.sh stock`.
The kernel-only RAM receiver intentionally idles; the harness bounds its own
QEMU lifetime and requires warm KHO, RAM-pass and ModelOS-ready markers.
All three final-series guests exited with QEMU status zero, GPU vendor
`0x10de`, and unchanged vfio-pci bindings; K2 intentionally has no token.
The GPU harness bounds a guest at 420 seconds and quits only its own QMP
socket. It checks the actual token against committed CPU reference data,
records commands/image hashes/host PCI state, and writes immutable run folders
plus `*-latest.json` pointers. A negative K2 exits nonzero; its deliverable is
the observed failure stage, not a false token-pass result. If vendor is
`0xffff`, `GPU_NEEDS_HOST_REBOOT` stops further GPU tests; no recovery is tried.

Raw traces, target/producer binaries and artifact disk are retained in
`/workspaces/kexec/`. Rebuilt headers can differ in declaration order; shared
payload bytes and interpreter expressions are checked against the measured
build. The tested cubin and weights are frozen separately from live L1 output;
packing verifies their SHA256 hashes. The [earlier source audit](../../results/archive/experiments/gpu-kexec/results/source-audit.json)
is historical provenance, not an assertion that its old checkout remains the
current receiver. Only this lane's paths are staged in ModelOS; other lanes'
work remains untouched.

## Cache-state attribution and corrected GPU default

The [completed experiment](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/results.md)
contains 12 separate guests: original versus MTRR/PAT-enabled receivers,
each cold and K1, three alternating blocks. Every payload/token check, GPU
drain and RM free passes. Source RAM is WB in all cases. Actual MSR/PTE
observations explain the earlier disparity:

| Receiver / entry | Destination mapping | Weight-copy median | Host first-token median |
| --- | --- | ---: | ---: |
| Original cold | UC-minus; Linux PAT init disabled | 50.567 s | 84.147 s |
| Original K1 | Inherited WC; Linux PAT init disabled | 65.017 ms | 30.556 s |
| MTRR/PAT enabled cold | Explicit WC | 64.696 ms | 32.982 s |
| MTRR/PAT enabled K1 | Explicit WC | 61.534 ms | 30.497 s |

Linux 6.18.57's pat_bp_init reads the existing PAT MSR and updates cache
encodings even when CONFIG_X86_PAT=n. The old warm receiver inherited the
producer's WC-capable table; cold had no WC slot and used UC-minus instead.
Here pat_enabled is Linux's support flag; hardware still interprets the PTE
cache bits using its existing PAT MSR.
The GPU profile now defaults to MTRR=y and X86_PAT=y, with sanitizer disabled.
This adds 12,288 bytes to these measured bzImages and requires no user-space
or process-VM support. The public-source default rebuild also passes a separate cold payload/token
and drain/free acceptance, excluded from the 12 performance samples.

These numbers repair a control; they do not demonstrate an OS advantage.
Cold and K1 host timing boundaries differ as described above. Their fixed
**target-boot** first-token medians are 29.654 s and 29.720 s; weights-ready
to token is 25.705 s on both paths. Including Linux preparation, fixed K1
QEMU-spawn to token is 39.741 s, versus 32.982 s for fixed cold. This prototype
reruns prefill and retains no request KV/cursor. A C2 recovery claim therefore
needs actual request-state resume against this corrected reload control,
using the same qualified backend. No SLO goodput or tuned-Linux win is shown.

See [every sample and range](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/results/samples.csv),
[artifact/source hashes](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/results/artifacts.json),
[preflights and deviations](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/plan.md)
and [self-review](../../results/archive/experiments/gpu-kexec/runs/pat-transfer/result-review.md).
One fixed preflight rejected its payload before copying (0x25); its exact
bad bytes were not captured. Fixed physical loader input with physical KASLR
was an uncontrolled fixture risk, not a proven cause of that failure. All
final producer/receiver command lines use nokaslr; every final payload check
passes. No failed matrix sample is excluded. No new K2 adoption claim is
inferred: the earlier WPR2 negative remains tied to its recorded image.

The observation-only public Linux commit is
[22ca1337e1cef84d4565df759d407dd4c268cdde](https://github.com/yunwei37/linux/commit/22ca1337e1cef84d4565df759d407dd4c268cdde).
Applied to base 1761a80d, it reproduces measured source tree
9e372985ca0cc0d7eb8f66a69aaadfc9f89ec27f exactly. Replay/compiler inputs are
pinned to ModelOS 1f5df47, avoiding newer L1 concurrency/TCP changes. Offline
recompilation produces the byte-identical cubin. Both source recipes compile;
no bit-identical kernel rebuild or independent reviewer is claimed.

```sh
# After provisioning the producer/artifact prerequisites above:
bash serve/gpu-kexec/pat-transfer.sh build
bash serve/gpu-kexec/pat-transfer.sh run
python3 serve/gpu-kexec/analyze-pat.py /workspaces/kexec/pat-transfer/matrix
```

Claude-only targeted design updates proposed: sections 8.2, 9.2, 13 and D2
still contain the superseded receiver-link blocker. Replace those status
sentences with the committed K1 pass/K2 WPR2 negative; retain the distinction
between retained data, rebuilt execution and unimplemented context adoption.
Any startup-performance wording should use the corrected cache-state control.

## Actual request-state continuation through K1

The [completed request-state experiment](../../results/archive/experiments/gpu-kexec/runs/request-state/results.md)
now retains actual GPU-generated FP32 KV and a request cursor alongside
weights/code. Linux stops the persistent kernel, snapshots a 58,782,728-byte
pointer-free arena, closes its context and publishes a versioned record in a
second 64 MiB KHO region. ModelOS validates it, initializes fresh RM, zeroes a
new allocation at a different GPU VA, restores state and produces the exact
next eight reference tokens. No old context/handle/queue is adopted.

Twelve separate guests cover checkpoints after 8/32 outputs, restore/serial
replay and three repetitions. All 96 successor token checks pass, GPU work
drains and RM frees succeed. CPL 0, mm=none and kernel-only/no-initramfs remain.
Two independently inspected KHO physical dumps validate state/history/cursor.
A one-bit corruption control rejects before inference launch. All exits
retain GPU vendor 0x10de.

| Checkpoint | Restore full-pause median | Serial-replay full-pause median |
| --- | ---: | ---: |
| After 8 outputs | 6.024 s | 39.233 s |
| After 32 outputs | 6.234 s | 65.969 s |

Pause includes quiesce, snapshot, context release, publication, shutdown,
kexec, new RM, validation/copy and the first new token. Immutable model and
successor-image preparation occurred before the old request started, outside
this boundary. Every restore sample misses the 5 s target. Gateway delivery
is unmeasured. The serial control is a mechanism ablation on the correctness
backend, not a tuned-Linux baseline. This is C2 state-continuity evidence,
not an OS performance win.

Exact tested Linux revision: effd7a9450f6b75a9addda1aa70779662c58aff7;
forward-port: bdf93d6f4feb0aa7512c4172b57251832ac92fdc. Tree-preserving merge
7753ce7de17420629a6cb431547a952400939236 preserves the measured revision in
public branch history without changing the integrated tree. See
[full source/artifact provenance](../../results/archive/experiments/gpu-kexec/runs/request-state/results/artifacts.json)
and the experiment report for ABI and source integration details. The builder
pins this measured revision directly; older backport recipes above describe
historical artifacts. NVIDIA source is unchanged this round.

A separate public-source build/pack and fresh restore acceptance also pass
(eight exact tokens; full pause 6.049 s), outside the timing matrix.

Next export/import the optimized backend's active KV and cursor, then run a
matched Linux checkpoint comparison at the same complete-pause boundary,
including gateway delivery. Multiple requests, repeated generations,
cancellation and exactly-once semantics remain open; this C prototype is not
the planned Rust-owned core. K2 live-GSP/context adoption remains negative.

## Matched Linux recovery and root-packaging control

The [completed 15-run comparison](../../results/archive/experiments/gpu-kexec/runs/linux-handoff/results.md)
replaces the kernel on both paths, retaining the same real GPU KV/cursor and
unchanged cubin. Full Linux also restores without prefix replay. All 120
successor token checks and releases pass; the RAM-root corrupted-state
control rejects before receiver CUDA init. Every exit retains 0x10de.
Linux is a comparison, never a ModelOS userspace helper.

At the 8-output checkpoint, full RAM-root Linux pauses 8.242 s,
tiny-bootstrap/block-root Linux 8.167 s and ModelOS
6.030s (medians, three guests each). The fastest observed
Linux/ModelOS ratio is 1.354x. At 32 outputs, the original RAM-root Linux
and ModelOS medians are8.141/6.138s;
the stronger block-root profile is not measured at that position.

The boot packaging control matters: full-root initramfs unpacking contributes
measurable pause. Combined boot/config, firmware/module and frontend costs
remain; this is not a pure process/VM-abstraction ablation or a C1/SLO goodput
win. All ModelOS samples still miss 5 s. See the linked report for every sample,
range, stage, source/config pin, scheduling deviation and reproduction command.
No new kernel or NVIDIA source change is required this round.

## 中文结论

KHO 接收端已解除链接阻塞，不必恢复进程虚拟内存、rmap 或 LRU；CPU 配置的
压缩内核增加 4 KiB。stock Linux → ModelOS 的 2 MiB RAM 交接、真实 Qwen 权重与
cubin 交接均通过。K1 在先释放 CUDA context、再正常 shutdown 后，ModelOS 能重新
启动 GSP，直接通过 RM 运行 GPU cubin，首 token 59039 与 CPU 参考一致；目标仍为
ring 0、mm=none、无 init、无 initramfs。K2 保留 context 并跳过 NVIDIA shutdown 后，
数据交接成功，但新 RM 在“WPR2 已启动、缺少有效预初始化状态”处返回 0x40，尚未
执行旧 handle 查询。早期未修正缓存配置的同镜像计时为 cold 85.32 秒、kexec 后 30.43 秒，后者不包含
预热 Linux 和准备权重时间；其搬运差异已由下述缓存状态实验归因，不能宣称 OS 性能收益。
真正接管需要 RM/GSP 队列、DMA、GPU VA 和对象生命周期的导入
协议；目前推荐先采用 K1，不应把数字 handle 的保存当作 context 恢复。

本轮已定位并修复 GPU 配置关闭 MTRR/PAT 引起的冷启动复制瓶颈：12 次正式测试全部
通过，cold 复制中位数从 50.57 秒降至 64.7 毫秒，首 token 从 84.15 秒降至 32.98 秒；
修复后的 K1 为 30.50 秒。压缩内核增加 12 KiB，未恢复进程 VM，guest 均退出且 GPU
vendor 为 0x10de。此前的大幅 kexec 优势主要来自错误缓存配置，不能作为论文性能
优势。这也是本轮进一步测试 KV 与请求游标恢复的起点。

本轮进一步完成真实请求状态恢复：GPU 生成的 KV 与游标通过第二块 64 MiB KHO RAM
交接，旧 context 正常释放，新 ModelOS 在不同 GPU VA 的清零 arena 中恢复。12 次
正向实验的 96 个后续 token 全匹配，损坏状态在推理启动前被拒绝。完整暂停中位数
为 6.024／6.234 秒，串行重算对照为 39.233／65.969 秒；所有恢复样本仍未达到 5 秒目标。
这证明免重算前缀的恢复机制，不能作为优于优化 Linux 的性能结论。下一步应接入优化
后端的 KV ABI，并在相同恢复与网关边界上比较 Linux；本轮没有实现 K2 context 接管。

公开源码固定版本的重新构建、打包与独立恢复验证也已通过（后续 8 个 token 全匹配，
完整暂停约 6.05 秒），不计入上述 12 次正式性能样本。

本轮补齐同样更换内核的 Linux 对照：两边均恢复真实 GPU KV，无需重算前缀。
15 次正向实验的 120 个后续 token 全匹配，损坏状态在 Linux 接收端 CUDA 初始化前拒绝。
8 输出位置：Linux 大 initramfs 为 8.242 秒，极小 initramfs 加只读根盘为
8.167 秒，ModelOS 为 6.030 秒。观测中位数较低的 Linux 对照与 ModelOS
的暂停比值为 1.354 倍，包含启动配置与驱动路径差异，不能当作稳态 OS 性能优势；
ModelOS 所有样本仍未达到 5 秒目标。下一步应在相同优化后端和调优后的 Linux 路径上
继续比较。本 lane 所有实验 guest 已退出，GPU 保持 0x10de。

后续候选实验（尚未运行）：让旧 GPU 常驻 kernel 保持运行，保守地保留其 DMA 可见
的 guest RAM，新内核先不构造 RM，而是验证并接续原请求队列，区分“GPU 能否继续
执行”与“新 RM 能否接管”两个问题。需要先验证新内核不会覆盖旧 DMA 页，记录 RAM
保留成本、guest PCI bus-master 状态与无法释放旧资源的限制；不能把单次队列继续
执行当作完整 context 生命周期接管，也不推断裸机 IOMMU 能同样工作。

当前原话48优先成熟 megakernel 框架。本轮冻结的手写后端只用于恢复功能与启动路径
对照，不作为高性能执行引擎。后续 K1 应接入 [megakernel lane 已选 DPS](../megakernel/README.md)
的已验证布局；上面的常驻执行候选也应优先复用成熟框架或其执行图，仅增加薄队列适配。


## Live GPU queue continuation (2026-11-02 UTC)

The [resident handoff experiment](../../results/archive/experiments/gpu-kexec/runs/resident/README.md)
now demonstrates a narrower positive K2 result: an already running GPU kernel,
its VRAM KV/weights and host command queue can continue across Linux → ModelOS
kexec without starting a new RM or launching another cubin. Three independent
guests produced 24/24 correct new reference tokens. Full pause median was
3.715 s (range 3.525–3.815); kexec-marker-to-first-token median
was 2.418 s, all with 100 ms marker polling. This is a functional C2
mechanism, not complete context/control-plane adoption or an optimized C1 result.

The matched controls identify a second shutdown requirement: skipping NVIDIA
shutdown alone is insufficient because generic PCI shutdown clears bus mastering.
After that clear, a correct pre-kexec idempotent source probe stops getting an ack,
even if the bit is restored before the jump. Keeping both NVIDIA state and PCI
bus mastering lets the probe and receiver continue. Normal NVIDIA teardown with
master retained also fails before the jump. All seven GPU guests exited with
vendor 0x10de; no own guest remains. The exact tested Linux pins, small opt-in
fork commits, raw logs, configs, controls and reproduction tools are linked above.

The 717 KiB receiver quarantines about 14.994 GiB of a 16 GiB guest, leaving
1 GiB scratch. It imports no CPU process or old RM object pointers. This proves
live data-plane continuity only: no safe epoch/cancel/reclaim protocol, new RM
allocation or bare-metal IOMMU adoption is established. The previous fresh-RM
K2 WPR2 guard result remains valid. The next step is the selected optimized
backend plus explicit ownership and lifecycle import, followed by an equally
tuned Linux comparison at the same external request boundary.

本轮已跑通驻留 GPU 任务跨 kexec 接续：3 次独立 VM 的 24 个新 token 全匹配，完整暂停
中位数 3.715 秒，kexec 标记到首 token 中位数 2.418 秒。关键是同时保留 NVIDIA
状态与 PCI bus mastering；同镜像的两个对照都在旧内核跳转前失去 GPU 确认。接收内核
约 717 KiB，仍为 CPL 0、mm=none、无 init、无 initramfs，但须隔离约 15 GiB 旧 RAM，
资源只在 VM 退出时回收。它证明 GPU 数据通路能继续，不等于新 RM 已完整接管，也不能
宣称优于优化 Linux。7 次 GPU guest 均已退出且 vendor 为 0x10de；下一步应把薄队列接到
选定的优化后端，并补齐 epoch、取消、回收和 IOMMU/中断生命周期。


发布记录：共享 checkout 的并发 L2 提交 `544b171` 收入了本 lane 已暂存的复现文件与
原始证据；已逐项核对 Git blob 与 SHA256，保留已发布历史。本 lane 的后续提交仅补充
这项归属与发布说明，未修改或重写其他 lane 的提交。


## Qualified DPS/TMA instance continuity (2026-11-02 UTC)

The [paired DPS handoff experiment](../../results/archive/experiments/gpu-kexec/runs/dps/README.md)
now runs the selected framework's TMA/mbarrier execution path in the kernel-only
receiver. Old Linux resolves the real CUDA device-helper relocation once; its
GPU code/mappings survive kexec, while ModelOS executes no libcuda or new RM.
Six independent guests pass 21,504 token comparisons (10,752 after kexec), covering
all five 64-output cases plus 128/128 in four rounds on each OS. Both shutdown
probes pass. This preserves a Model Instance and starts new whole requests; it
does not continue an interrupted Request or adopt RM allocation/free lifecycles.

With matched atomic scheduling and identical cubins on both OSes, TMA measures
447.042 tok/s on Linux and 447.036 on ModelOS; emulated copy/barriers measure
351.767 and 352.050. TMA gains 1.269807x on ModelOS and 1.270847x on Linux.
That gain belongs to the compatibility execution path, not the OS. The same-TMA
OS ratio is 0.999986x; there is no measured best-OS advantage. Original auto/CLC
DPS and SGLang remain different configurations and are not surpassed here.

TMA full pause to the first completed new 64-output request is median 1.507s
(range 1.406–1.808s); from the kexec marker it is 0.703s. Polling resolution is
100ms. These include source publication/probes and exclude initial preparation,
image preloading and gateway reconnect. They are not streaming TTFT, interrupted
request recovery, or full C2 service acceptance. The receiver still quarantines
about 15GiB of its 16GiB RAM. All six guests exited with vendor 0x10de, with no own
guest retained. Public source pins, raw arrays/logs, configs, analysis, limits and
reproduction commands are in the linked report.

本轮把选定 DPS 的原生 TMA 路径带过 kexec：6 个 VM、21,504 个 token 比较全通过，
其中 10,752 个在 ModelOS 内完成。ModelOS TMA 为 447.036 tok/s，emulated 路径为
352.050，约快 27%；Linux 同样获得这项收益，因此不能归为 OS 优势。切换后的首个
完整新请求交付中位数为 0.703 秒，完整暂停为 1.507 秒；这不是中断请求的续 token，
仍需约 15GiB 内存隔离且没有 RM 生命周期接管。下一步应保留该已验证后端，量化并
缩小真正 DMA 页面所需的保留范围，随后验证回收和相同外部边界上的性能。


## Conservative free-page transfer and real capacity reuse

The [five-guest RAM-reuse experiment](../../results/archive/experiments/gpu-kexec/runs/buddy/README.md)
now replaces whole non-scratch RAM quarantine with a conservative source buddy-free
transfer. At the final stopped-CPU/IRQ-disabled source boundary, an allocation-free
snapshot records actual free-list heads/orders. The receiver protects its own boot
reservations and KHO scratch before releasing only validated source-free pages.
All source non-scratch in-use pages remain retained; no GPU-only ownership minimum
or RM allocation/free adoption is claimed.

Three reclaim guests return 12.739–12.819 GiB of a 16 GiB guest, reducing remaining
non-scratch reservation from 14.994 to median 2.182 GiB. Each fills and holds an
ordinary 8 GiB allocation while completing 24 GPU requests, checks every byte and
frees every test block with zero corruption. Policy-off and checksum-corrupt
controls return zero pages and deny the same arena. All five guests pass 17,920
token comparisons (8,960 after kexec); all captured bitmaps independently pass
population/queue checks and the intentionally corrupted checksum is rejected.
Same selected DPS/TMA math, cubin and FP16 weights are reused unchanged.

Median arena fill is 0.625s and later full scan/free 0.554s. Median full pause to
the first completed new 64-output request is 2.113s; from kexec it is 1.308s,
including reclaim and filling 8 GiB. This is not streaming TTFT or interrupted
Request continuation. Warm ModelOS throughput is 446.329 tok/s, approximately the
same as Linux; there is no OS throughput advantage. The result establishes real
capacity reuse, not the project's target best-system or external C2 acceptance.
The 738,304-byte receiver is 4096 bytes larger than the prior qualified profile.

Exact measured source `9d2e1a00a` and receiver `fbdace04e` are reachable in the
public Linux fork; forwardports preserve newer trim work. Integrated tip
`c4fb402b9` is recorded separately and not claimed tested. Raw logs, all token
arrays, configs, losslessly compressed original bitmaps, hashes, build errors,
analysis and reproduction scripts accompany the linked report. All GPU guests
used the shared lock and exited with vendor `0x10de`; no own guest is retained.
Old GPU-owned RAM/resources remain retained until VM exit. Next is explicit GPU
lifecycle/ownership transfer and measurement at the real external service boundary.

本轮把 kexec 后“保留几乎全部 RAM”推进到保守回收：三个 VM 归还 12.74–12.82 GiB，
剩余隔离中位数从约 15 GiB 降至 2.18 GiB。每次在 GPU 继续解码时填充、持有并逐字节
校验 8 GiB，最后全部释放；禁用回收和破坏校验和的对照都正确拒绝该分配。五个 VM
共 17,920 个 token 比较全部一致。含填充 8 GiB 的 kexec 到首个完整新请求中位数
1.308 秒；吞吐约 446 tok/s，与 Linux 相近，不能声称 OS 吞吐优势。GPU 自身占用
的旧页和 RM 生命周期仍未接管，下一步应验证明确的资源所有权和真实服务恢复边界。


## Qualified DPS request continuation across kexec

The [request-continuation experiment](../../results/archive/experiments/gpu-kexec/runs/continuation/README.md)
now carries six distinct parked requests through one planned handoff on the
qualified DPS/TMA backend. Native `start_pos` plus retained GPU KV resumes at the
next token; no attention/GEMM arithmetic is changed. Three guests each at outputs
8 and 32 complete all 36 requests with exact concatenated reference sequences.
A seventh guest with a valid checksum but inconsistent position rejects before
new GPU submission. Both non-mutating shutdown probes pass. All 19,172 numerical
comparisons pass: 2,724 in ModelOS, of which 1,968 are genuinely resumed tokens and
756 are recomputation controls. This expands the prior instance-only DPS result.

Kexec-to-first-valid-resumed-token medians are 0.403s for both splits, at 100ms
host polling resolution. The source-quiesce medians are 0.704/0.403s, including
publication wait; inherited 1s source-file polling makes that split difference
non-causal. Timing excludes preparation, earlier prefix compute, image preloading
and gateway reconnect. This is not client-observed TTFT/ITL or a P99 guarantee.
Retained next-command wall medians are 4.548/4.504ms versus 37.316/65.303ms for
identical-DPS prompt/prefix recomputation. Those are component work costs; Linux
also passes native continuation, so this is retained-KV reuse, not an OS-only
performance lead. A same-backend Linux handoff/service boundary comparison remains.

The 738,304-byte receiver uses measured public Linux `7da29421d`; forwardport
`f6cd885db` and provenance merge `75d460bb9` preserve newer trim/L1 work. The
combined tip is not claimed tested. All seven guests exit with vendor `0x10de`,
release the shared lock and leave no own VM running. Raw tokens/logs/configs,
compiler/build errors, hashes, timing details and reproduction commands are in
the linked report. GPU arenas and old GPU-owned host state remain retained until
VM exit; no general RM lifecycle, cancel/release or restartable Request ledger
is established. Next is real gateway sequence/reconnect integration and a fair
Linux control, while keeping the chosen backend and numerical semantics fixed.

本轮把成熟 DPS 后端从“切换后接新请求”推进到“续完已有请求”：输出第 8/32 个 token
时分别做三次切换，共续完 36 个请求；错误游标对照在新 GPU 提交前被拒绝。七个 VM
共 19,172 个 token 比较全部一致，其中 1,968 个是 ModelOS 真正续出的 token。
kexec 到首个有效续 token 中位数约 0.403 秒，测量分辨率为 100 毫秒；仍未包含网关
重连，也没有相对 Linux 的 OS 吞吐优势。GPU 资源生命周期尚未接管；下一步应接入
真实客户端的序号与重连恢复，并按相同边界比较 Linux。


## Client-visible TCP recovery with a same-core Linux control

The [external TCP experiment](../../results/archive/experiments/gpu-kexec/runs/tcp/README.md)
now receives real client prompt IDs, hands off six parked DPS requests, reconstructs
the TCP listener and resumes by request generation/acknowledged sequence. Three
ModelOS and three full-Linux successors finish all 36 requests: 2,688 logical IDs
match the HF reference, with 1,536 genuinely new receiver tokens. Two intentional
lost-ACK retransmissions per guest are deduplicated without extra GPU commands;
a stale generation rejects before submission. Every guest has exactly 256 new
GPU serials and completes all ACK/budget state. This extends console-only C2 to
the external token transport boundary, while Linux's success shows the mechanism
is not exclusive to ModelOS.

Client HANDOFF→first valid new-token pause is median 0.475s (0.472–0.476) on
ModelOS and 1.355s (1.354–1.359) on the full-Linux same-core control. Kexec-marker
intervals are 0.455/1.339s; all remaining requests finish in 2.560/2.860s after
HANDOFF. This diagnostic boot profile is not a tuned-Linux startup comparison:
early/normal serial consoles duplicate Linux records and reconnect/IP readiness
amplifies timing differences. No 1.3x overall or C1/P99/goodput claim follows.
ModelOS command wall time is actually slower (7.377ms versus4.640ms); GPU/CPU
timer decomposition is missing and is the next performance priority.

The initial complete preflight's 3.045s pause exposed a 3s HELLO timeout. Its
raw results remain; both final profiles use the same100ms HELLO /3s steady read
policy. Linux parser errors from duplicate printk and interleaved BusyBox init
markers are preserved and recomputed from unchanged raw data, not counted as
runtime failures. No numerical/protocol run failed. All guests exited with
vendor0x10de and released the shared lock. Source/target/config/cubin hashes,
original client events, correction history and reproduction scripts accompany
the linked report. No own VM remains running.

Measured public Linux `bcf6a28cf` builds both profiles; forwardport `61e600103`
and public integration `d00c119b7` have the identical source tree. The kernel-only
image is979,968 bytes and has no target initramfs/userspace; full Linux retains
normal MM/exec and a minimal idle initramfs. Runtime service threads are mm=none;
ModelOS shows CPL0/pid1_mm=none. Source CUDA preparation remains outside ModelOS.
No RM allocation/free/reset adoption, device-resource reclamation, durable ACK
state, arbitrary crash recovery or native GB10 claim is added.

本轮实现了客户端可见的 TCP 恢复：六个 VM 共续完36个请求，2,688个逻辑 token
全部正确；每次两次丢 ACK 重发都正确去重，GPU 没有重复计算，错误代次在提交前
被拒绝。该配置下恢复暂停中位数为 ModelOS0.475秒、同核 Linux1.355秒；但完整
剩余请求交付仅为2.560/2.860秒，且 ModelOS逐 token命令更慢，因此尚无整体性能
优势或1.3倍目标的证据。下一步应分解并修复这项命令开销，再去掉诊断日志和重连
策略的影响做公平性能比较；GPU资源生命周期仍未接管。


## Correcting unmatched CPU proof load in the GPU serving profile

The [completion-wait experiment](../../results/archive/experiments/gpu-kexec/runs/state-cost/README.md)
finds that the previous GPU-profile ModelOS path launched four continuously
running integer CPU proof workers, while the Linux control did not. The original
checksum hypothesis is contradicted: a real initial trace measures2.511us CRC
against7.361ms completion wait,1.206ms inside the GPU bracket, and one positive
cond_resched return per command. The unnecessary hot-state optimization was
removed; checksum/ACK/recovery semantics remain unchanged.

Unused GPU-profile workers now park interruptibly by default. The existing CPU
serving path remains unchanged; an explicit modelos_kexec_busy_probe reproduces
the former load for attribution. The final same-image busy/parked and full-Linux
matrix has3 independent guests per condition. All4032 logical tokens/2304 new
receiver outputs pass,18 wire replays deduplicate without extra compute, stale
generations reject, and all final request checkpoints have identical valid bytes.
Native QMP captures timing/checkpoint memory only after client completion.

Median command time drops from7.807ms with proof load to4.653ms parked; full
Linux is4.638ms. GPU brackets stay about1.21/1.19/1.19ms, while successful
cond_resched returns fall from1 to0. Client HANDOFF→all-remaining-request
completion improves2.523→1.750s (1.442x over the old internal load). Post-first-
token drain is1.280s on parked ModelOS versus1.269s on Linux: approximately equal,
not an intrinsic OS win. The shorter ModelOS boot/reconnect profile is still not
a tuned-Linux startup comparison. This fixes an unfair artifact condition; it
does not prove the target1.3x advantage over existing systems.

Both corrected paths still wait about4.64ms for a1.19ms GPU timer bracket. The
remaining gap includes dispatch/pre-post-bracket/coherence/completion and cannot
be labelled pure CPU time. That common queue/streaming granularity is the next
performance target. Per-token CRC+ACK costs only about1.3–1.5ms across all256
commands; no integrity check should be removed on the earlier speculation.

Measured source951e21910 and preliminary diagnosticb5f9fe759 are preserved in the
public Linux fork via forwardports2c6ba33ca/06aab862a and merge7a3e06828. Newer
integrated trim changes were not separately rebuilt here. All10 actual guests
(nine final plus the preliminary) exit with vendor0x10de and release the GPU;
no own VM remains. Preparation I/O/canceled own-build history and a shadowed-loop-
variable checker TypeError are retained, with unchanged real outputs revalidated.
Raw logs, client events, memory captures, configs, hashes and reproduction are in
the linked report; protected design documents and other lanes remain untouched.

本轮找到并修复了不公平的原型负载：GPU配置原先额外运行四个整数压力worker，而
Linux对照没有。九个最终VM的4032个逻辑token全部正确；休眠无任务worker后，完整
剩余请求交付从2.523秒降至1.750秒，相对旧配置快约1.44倍。公平比较下，ModelOS/
Linux命令时间为4.653/4.638毫秒，几乎相同，不能当作OS固有优势。校验和仅约2.5
微秒，最初猜测被否定，未删除完整性检查。下一步应优化两边共有的GPU队列与流式
提交开销；资源生命周期和整体SOTA优势仍未证明。


## CTA-leader polling for the retained GPU command queue

The [complete queue-polling experiment](../../results/archive/experiments/gpu-kexec/runs/queue-poll/README.md)
changes only the resident DPS outer command adapter: one leader per CTA polls
the mapped host command, then broadcasts the serial with block barriers. Math,
weights, receiver kernels, TCP/request/KV/ACK/checksum behavior stay unchanged.
The original all-thread adapter is the component ablation; full Linux receives
the same candidate as the strongest runnable same-engine OS control.

Twelve final GPU guests pass5376 logical reference IDs and3072 new receiver
outputs,24 intentional replays with no extra GPU commands, stale-generation
rejection, and identical independently checked final physical request snapshots.
ModelOS command median changes 4.604→1.577ms
(2.920x); full Linux changes 4.610→1.565ms
(2.946x). ModelOS HANDOFF→all-request completion is
1.736→0.936s.
The matched Linux improvement attributes the win to the common GPU adapter,
not an intrinsic OS advantage. The refreshed design also requires >=2x SGLang
(quote56), which this experiment does not establish. GPU timer brackets remain separately reported;
wall-minus-bracket is not all CPU cost, and coalescing prevents treating thread
counts as PCIe transaction counts. This does not meet the design's >=1.3x
advantage over the strongest same-hardware baseline.

A pre-repair Linux guest passed the actual client but failed the unchanged idle-
init marker check. All three pre-repair guests are preserved. Redirecting that
same diagnostic to native/dev/kmsg fixes observation; a separate no-GPU setup
guest validates it, then the complete12-cell matrix is rerun. No pre/post-repair
timing is pooled, no token criterion is relaxed, and the rebuilt target Linux
initramfs is explicitly distinguished from the original hash. No kernel/driver
source change or GPU arithmetic optimization is hidden here. All15 actual GPU
guests exit with vendor0x10de; resources remain retained until VM exit.

本轮把常驻GPU队列从所有线程轮询改为每个CTA一个线程轮询、块内广播。十二次
最终客体的5376个逻辑token全部正确，ModelOS单命令从
4.604降至1.577毫秒；Linux也获得类似收益，因此是共有队列实现优化，
不是OS固有优势。原控制台观察失败和三次前期客体全部保留，修复日志输出后重跑
完整矩阵。SGLang两倍及强基线1.3倍、生产SLO及RM控制面接管仍未完成。
