# Kexec/KHO GPU handover experiment

Scope: `serve/gpu-kexec/`, this report, and `/workspaces/kexec/` in
`yunwei356/modelos-vfio`. The L1 and L2 trees and the trim lane's public
branches are read-only inputs. This brief is not appended to the operator's
instruction log; only the operator's own quote 35 belongs there.

## Versions and mechanism

The source audit is reproducible with `python3 serve/gpu-kexec/source-audit.py`.
It records commits, file hashes and line references in
`/workspaces/kexec/source-audit.json`. The first checkout of the ModelOS fork
was `6595a5c0983133005c51a1b16e4805cde5209bab`; stock Linux is v6.18.57.
NVIDIA is 615.78.08, upstream commit
`1a82fbfda8f321b056eb3568850f9316c5e465c5`.

The version-specific authority is
[6.18.57 KHO source](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/tree/include/linux/kexec_handover.h?h=v6.18.57),
not the moving latest documentation. This version has
`kho_add_subtree(struct kho_serialization *, const char *, void *)` and
`kho_retrieve_subtree(const char *, phys_addr_t *)`; newer documentation
shows a different API. It requires `kho=on` at boot, in addition to
`CONFIG_KEXEC_HANDOVER=y` on both kernels.

KHO preserves explicitly registered physical pages/folios/vmalloc backing
pages and FDT metadata. It does not serialize arbitrary C object graphs,
repair kernel pointers, preserve CPU virtual addresses, or automatically
serialize a device driver's state. The FDT ABI is `kho-v1`. Subsystems own
and validate their own sub-FDT ABI. The receiver recreates memory mappings;
it does not inherit the old kernel's page tables.

The built-in memblock participant preserves named `reserve_mem=` ranges.
Both kernels must request the same name, size and alignment. The successor
looks up `modelos-image` with `reserve_mem_find_by_name()`; revival uses the
physical range recorded in memblock's KHO subtree. A future model manifest
can place weight and cubin offsets, lengths and hashes within this range.
The present RAM test uses a 2-MiB deterministic byte pattern. It is not a
weight handover or an inference result.

`serve/gpu-kexec/kho.config` enables KHO and disables deferred page init.
Kconfig additionally selects `KEXEC_FILE`, `LIBFDT`, CMA and memory isolation;
resolved test configs also enable migration. These dependencies need actual
compile/link validation against the trimmed MM implementation. Enabling the
config alone is not acceptance.

## Experiments and acceptance boundaries

1. RAM prerequisite: stock 6.18.57 to stock 6.18.57, same named reserved
   region and exact byte validation. `ram-test.sh` uses a guest-only GPL
   module; it does not change either kernel tree. Four vCPUs/4 GiB, no VFIO
   devices and no GPU lock needed. This isolates KHO failures from GPU state.
2. K1: full 6.18.57 Linux/NVIDIA to kernel-only ModelOS/NVIDIA, normal
   shutdown. Require GSP/RM initialization, a checked cubin result and
   host-observed elapsed time from the pre-kexec marker to that result.
3. K2: explicitly skip NVIDIA teardown on the producer; hand over a validated
   manifest of live allocations/queues/RM state, then instrument the new RM's
   attach attempt. Require an exact error stage/status or a checked result.
4. Compare cold boot and kexec to first checked generated token only after
   the GPU token engine exists. A `GPU_READY` log or cubin pass cannot stand
   in for a first-token measurement.

GPU experiments must use `flock /workspaces/gpu.lock <command>` for their
entire guest lifecycle, stay at or below 32 GiB, and inspect the host GPU
vendor after exit. A value of `0xffff` stops further GPU work. This lane
never changes host bindings, resets a host device or recovers the host.

## K2 source boundary

Stock `kernel_kexec()` calls `kernel_restart_prepare()`, `syscore_shutdown()`
and `machine_shutdown()`. The NVIDIA PCI shutdown callback
`nv_pci_shutdown()` calls `nv_pci_remove_helper(pci_dev, false)` and clears
PCI bus-master enable. Adapter teardown includes `rm_shutdown_adapter()`;
the adapter path also contains an optional FLR branch. Thus normal kexec
is not by itself proof of "no bus reset"; the executed branches must be
instrumented in a hardware run.

No `kho_preserve*`, `kho_retrieve_subtree` or `register_kho_notifier` participant
exists in the audited stock NVIDIA source. Skipping its shutdown callback
alone does not keep its host allocations out of the successor allocator,
reconstruct DMA mappings, reconnect MSI/interrupt handlers or recreate the
RM object/handle namespace. Passing numeric handles through KHO is not
sufficient to make them valid in a fresh RM instance. This is a source
finding, not a measured claim that a particular GSP attach call fails.

Any required producer/receiver changes must be small separate commits in
the trim-owned public fork branches, with exact hashes recorded here. No
source changes have yet been proposed as a successful adoption mechanism.

## Results

| Experiment | Observed result |
| --- | --- |
| Stock 6.18.57 + KHO build | Passed, four build jobs |
| ModelOS KHO core object | Compiled |
| Stock-to-stock kexec/KHO RAM continuity | Passed: `kho_boot=0` then `kho_boot=1`; 2,097,152 bytes checked individually |
| Named region before/after | Physical `0x17ba00000`, FNV32 `6f9c9dc5` in both kernels |
| ModelOS + KHO + debugfs | Link failed: removed debugfs/VFS interfaces |
| ModelOS + KHO, debugfs disabled | Link failed: migration/rmap/LRU and other removed interfaces |
| K1 GPU reinitialization / checked cubin | Not run: target image does not link |
| K2 running-GSP/context adoption | Not run: same prerequisite; no measured attach error yet |
| Cold / kexec to first GPU token | Unknown; no GPU token execution qualified in this lane |

The [RAM result](../../serve/gpu-kexec/results/ram-result.json),
[console excerpt](../../serve/gpu-kexec/results/ram-excerpt.log),
[build result](../../serve/gpu-kexec/results/modelos-build-result.json),
[link errors](../../serve/gpu-kexec/results/modelos-link-errors.log) and
[source audit](../../serve/gpu-kexec/results/source-audit.json) are committed.
Full logs, compiled images and module artifacts remain in `/workspaces/kexec/`.
Resolved configurations are stored beside the results. Neither source tree
was modified. No GPU guest was started by this lane and no shared GPU lock
was taken; the RAM-only guest powered off after the warm check.

The first RAM attempt did ordinary kexec without finalizing KHO, so both
boots reported `is_kho_boot()=0`. That run is rejected. The final test writes
`1` to `/sys/kernel/debug/kho/out/finalize` before `kexec -s -l`; the warm
probe now requires `is_kho_boot()=1` and refuses to initialize the pattern
on a warm attempt. This prevents a false pass from rewriting the test data.

The successful RAM test includes no NVIDIA driver, model weights or cubin.
It establishes the named-region transport only. Reusing the old physical
address by coincidence without a KHO boot is not accepted.

### Reproduction

Workspace prerequisites: GCC/binutils, make, flex, bison, bc, libssl-dev,
libelf-dev, kexec-tools, static BusyBox, cpio/gzip, Python, QEMU and KVM.
Run inside `/workspaces/repository`:

```sh
serve/gpu-kexec/build.sh stock
serve/gpu-kexec/ram-test.sh
# Compile-only target check; currently expected to fail at final link:
serve/gpu-kexec/build.sh modelos
python3 serve/gpu-kexec/source-audit.py
```

The RAM test runs a four-vCPU/4-GiB guest with no VFIO devices, powers off
on completion and bounds its own QEMU lifetime to 180 seconds. It builds
only a guest test module; nothing is installed into the running host.
The stock producer debugfs finalization interface is deliberate; the
kernel-only receiver must not restore VFS just to provide that interface.

### Required trim-lane integration before K1/K2

The exact config-enabled receiver cannot currently be linked against the
trimmed memory subsystem. With debugfs disabled, missing symbols include
`rmap_walk`, `rmap_walk_locked`, `page_vma_mapped_walk`, `__put_anon_vma`,
`folio_add_anon_rmap_ptes`, `folio_add_file_rmap_ptes`, `lru_add_drain`,
`folio_unlock`, `_copy_from_user`, `vmlinux_build_id` and
`init_vmlinux_build_id`. The complete list is in the build result.

A small receiver-only KHO configuration split is the next integration to
agree with the trim lane: retain FDT/preserved-page recovery and named-region
revival, separate outgoing kexec file loading/debugfs and CMA/migration
producer machinery, and link-check against the trimmed MM. Simply restoring
anonymous VMAs, reverse mapping and the userspace file-loader interfaces
would contradict the kernel-only contract. This report is the coordination
artifact; no changes were pushed into either trim-owned fork branch.

After that prerequisite, embed matching NVIDIA firmware in the target and
use the published direct RM adapter. K1 must log the actual shutdown/reset
branches and require a checked cubin after reinitialization. K2 needs an
explicit driver-owned serialization/adoption ABI for allocation lifetimes,
GPU VA, queues, GSP transport, interrupts and DMA/IOMMU state; an old handle
number alone is not a replayable context. Keep failed attach status and stage
literal. L1's persistent request queue and GPU decoder are further prerequisites
for the requested first-token comparison. No GPU timing is inferred here.

## 中文进展

已固定两侧 6.18.57 源码并核对 KHO 的实际 API、保留范围和 NVIDIA shutdown
路径。KHO 保留的是显式登记的 RAM 与元数据，不自动恢复 RM/GSP 对象。
stock 6.18.57 → stock 6.18.57 的 KHO 交接已实测通过：warm 侧确认
`kho_boot=1`，同一物理区的 2 MiB 数据逐字节一致。
ModelOS 启用 KHO 后最终链接失败；去掉 debugfs 后仍缺少 migration/rmap/LRU
等已裁除实现。因此 GPU K1、K2 和首 token 计时尚未进行，不能把构建阻塞
宣称为 GSP 接管失败。报告已给出精确符号清单和 trim lane 所需的接收端依赖
拆分建议；本 lane 没有修改其他 lane 的文件或两个公开 fork，也没有占用 GPU。

## 2026-11-01: receiver link and stock-to-ModelOS RAM acceptance

The private tree now links and boots with the trim lane's receiver-only draft,
`CONFIG_KEXEC_HANDOVER_RECEIVER=y`. This retains original incoming KHO restore
functions and omits outgoing serialization/file loading/CMA. It does not
restore process VM, reverse mapping or LRU. An attempted full MM dependency
closure was abandoned because it pulled unrelated page-cache/VFS roots.

Actual options: KEXEC_HANDOVER=y, KEXEC_HANDOVER_RECEIVER=y; KEXEC=n,
KEXEC_FILE=n, CRASH_DUMP=n, CRASH_HOTPLUG=n, KEXEC_HANDOVER_DEBUG=n,
KEXEC_HANDOVER_DEBUGFS=n, DEBUG_FS=n, CMA=n, MIGRATION=n, MEMORY_ISOLATION=n.
The baseline already enables RELOCATABLE. The exact resolved delta is retained
with the [result](../../serve/gpu-kexec/results/receiver-20261101/result.json)
and [console excerpt](../../serve/gpu-kexec/results/receiver-20261101/boot-excerpt.log).

Stock 6.18.57 kexecs into the kernel-only receiver: `kho_boot=1`, physical
0x17ba00000, 2 MiB checked byte for byte, FNV32 6f9c9dc5; then CPL 0 and
PID-1 mm=none with four workers. The receiver's early serial console needs
`earlyprintk=serial,ttyS0,115200 keep_bootcon`; a missing console was not
accepted as a failed boot. The test's own QEMU was stopped after 20 seconds
because the kernel-only target intentionally idles. No GPU was attached.

Size on identical compiler/base configuration: bzImage 721,920 -> 726,016
bytes (+4,096); ELF text 3,277,592 -> 3,281,411 (+3,819), data 1,370,444 ->
1,371,528 (+1,084), BSS unchanged. Cost includes a small RAM check initcall.
These are CPU profile costs, not a GPU driver/image comparison.

The exact options and cost were delivered to the trim Workspace at
`/workspaces/logs/kexec-trim-handoff-20261101.md`; delivery was checked by
reading the file back. Hot agent-message transport is unavailable, so
consumption by the running trim session is unverified. Source provenance is
the trim-owned draft; its complete applied diff remains at
`/workspaces/kexec/receiver-complete.patch` until canonical fork publication.
The prior build-failure table above is historical and is superseded for RAM
receiver linkage. GPU K1/K2 and first-token measurements remain pending.

## 2026-11-01: K1 GPU bring-up and checked first token

The [cold result](../../serve/gpu-kexec/results/gpu-k1-20261101/cold-result.json)
and [normal-shutdown K1 result](../../serve/gpu-kexec/results/gpu-k1-20261101/k1-result.json)
passed. Both sides use Linux 6.18.57; producer NVIDIA/UVM are compiled from
615.78.08 source. Guests have 16 GiB and four vCPUs and run under the global
GPU lock, released between experiments. All host functions remain vfio-pci;
GPU vendor after each exit is 0x10de. No host reset or binding change occurs.

The producer runs and checks smoke.cubin, releases the CUDA context normally,
then requests weights/cubin from its read-only artifact disk. A guest module
copies 1,192,235,008 weight bytes and the 94,208-byte qwen.cubin into the named
1280-MiB KHO reservation. The manifest contains offsets/lengths, both FNV32
checksums, producer TSC, mode and diagnostic RM identifiers. The successor
finds the region by its KHO name, checks all payload bytes and extracts
`.text.qwen_persistent` from the handed-over ELF cubin. Firmware and resource/
constant-buffer metadata are built into the kernel. There is no filesystem,
init, initramfs, libcuda or CPU decoder in the successor. One persistent GPU
launch processes the first prompt and returns the checked first token.

| Functional observation | Cold guest | K1 normal context release + shutdown |
| --- | ---: | ---: |
| Checked first token | 59039 | 59039 |
| Host-observed first-token seconds | 82.893 | 30.548 |
| Target weights-ready kernel timestamp | 53.699 s | 4.005 s |
| Target first-token kernel timestamp | 79.594 s | 29.795 s |

Cold timing begins at QEMU spawn; K1 timing begins at the producer's
`KEXEC_EXEC_BEGIN`, excluding warm-Linux boot/model preparation. Polling
resolution is 100 ms. These are single functional measurements with different
prior hardware state, not controlled performance claims. Most of the observed
delta precedes decoding: weights-ready to token is approximately 25.9 s in
both. Transfer/cache/clock state has not been isolated. The cold run predates
an extra early payload-check call in the target, so image hashes differ.
The [artifact manifest](../../serve/gpu-kexec/results/gpu-k1-20261101/artifact.json)
keeps this limitation explicit and retains the accepted K1 image on the PVC.

A separate K1 attempt kept the CUDA context open until normal device shutdown.
That [attempt failed](../../serve/gpu-kexec/results/gpu-k1-20261101/k1-held-context-result.json):
`_kgspBootGspRm: unexpected WPR2 already up`, RmInitAdapter
`(0x62:0x40:2130)`, then the direct RM probe status `0x26`. Releasing the
context before normal shutdown was necessary for the passing K1 recipe.
The producer's NVIDIA FLR wrapper was instrumented and was not called in the
passing K1 run; the scripts request no PCI reset. This does not constitute a
hardware trace of every reset signal or firmware-internal reset.

The receiver-only KHO change is now canonical in public Linux commit
ce804470d1510fce093fb1b49f03b99adaa0f26c. The private GPU measurement hooks
are being isolated behind a test-only option so the default five-prompt L1
workload remains unchanged. K2's independent skip-teardown experiment is next.

## 2026-11-01: K2 precise negative result

The [K2 result](../../serve/gpu-kexec/results/gpu-k2-20261101/result.json)
and [console excerpt](../../serve/gpu-kexec/results/gpu-k2-20261101/boot-excerpt.log)
show a live old CUDA context and successful producer RM class queries
(`root=c1d0000e`, `device=5c000002`, 122 supported classes). The producer
GPU .shutdown callback printed `keep=1` and `KEXEC_NVIDIA_SHUTDOWN_SKIP`.
Other generic PCI/IRQ/device shutdown is not bypassed. The successor reported
KHO payload success for all 1,192,235,008 weight bytes and all 94,208 cubin
bytes, with the same physical reservation and checksums as K1.

The exact failure is before context adoption: `_kgspBootGspRm()` in NVIDIA
615.78.08 `src/nvidia/src/kernel/gpu/gsp/kernel_gsp.c:5438-5450` checks
`kgspIsWpr2Up_HAL()` and the absence of
`PDB_PROP_GPU_PREINITIALIZED_WPR_REGION`. It prints
`unexpected WPR2 already up` and returns `NV_ERR_INVALID_STATE` (0x40).
The console then prints RmInitAdapter `(0x62:0x40:2130)` and PCI probe
`ret=-5`. The consumer cannot acquire the device: its later printed 0x26
is the probe's initialized `NV_ERR_INVALID_DEVICE` fallback after the
open failed, **not** a returned status from an old-handle RM.Control call.
The old-handle query was instrumented but never reached.

Therefore this test does not adopt the running GSP or context and has no
first-token time. It also does not prove that generic adoption is impossible.
The failure establishes that the fresh RM boot path does not accept this
live WPR2 state as a valid preinitialized handover. We did not force the
preinitialized property or bypass the guard without its required state.

What actually crossed KHO: named physical reservation and FDT metadata, flat
weights, cubin, sizes/offsets/FNV checksums, mode, old RM client/device/
subdevice identifiers and a diagnostic producer TSC. What did **not** cross:
serialized RM object graphs/locks, GSP RPC queue allocations and their DMA
addresses/indices/sequence state, GPU VA mappings/channel/USERD/GPFIFO state,
IRQ ownership, or a vendor-defined resume/import contract. A valid adoption
path needs a driver-owned ABI for these states, plus firmware/image identity
and explicit memory lifetime/DMA protection. Merely keeping old numeric
handles and skipping shutdown is insufficient in this tested path.

The guest exited normally through this lane's QMP cleanup; vendor remained
0x10de and all four functions stayed vfio-pci. No host recovery was attempted.
K1 is the working route with deliberate context release; K2 is a measured
negative at the GSP bootstrap guard.
