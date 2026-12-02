# Linux kernel trimming for ModelOS

当前 M4 运行时模型对象、可变核心角色和真实 TCP 验收见
[dynamic.md](dynamic.md) 与 [conformance](../conformance.md)。早期固定布局/角色
结果是历史阶段；quote 101 的运行时机制与 GPU 集成阻塞在新报告中单列。
GPU 新 profile 的合并由 trim 负责；下文旧 checkpoint 保留当时的职责与证据。

This lane tests a Linux-derived, single privileged address space in an x86-64
VM. It also validates a bounded CPU model service; GPU hardware belongs to the
serve lane. Sources and measurements
are kept separate: prior work motivates the method; only VM logs establish a
working configuration. Linux and driver sources live outside this repository.


## Current checkpoint: PCI, platform and bus user attributes

Linux pin [`43bb13fd35c3e68d3c088dcc34b60584c10ed4da`](https://github.com/yunwei37/linux/commit/43bb13fd35c3e68d3c088dcc34b60584c10ed4da); NVIDIA
stays qualified at `194190ef8111df5b95eee594b8750afa2646b03f`.
The source manifest is **27 core / 28 with KHO**, both applied independently to
v6.18.57. [Series proof](bus-attributes/series-application.json), [serving recipe](serving-rebase.md).

The cut excludes PCI dynamic-ID sysfs parsers/groups, platform modalias/NUMA
attributes and the bus driver-override attribute group/registration. PCI/driver
matching, kernel APIs and actual device lifetimes are unmodified. C/Rust stay
**609 KiB**, CPU service **913 KiB**; the matched cut removes **23 sized symbols,
952 ELF bytes and 151 active CPU-service source positions**. Six builds, cold
four-worker entry checks, actual 320-token/concurrency/cancel/lifetime service,
warm KHO and normal-Linux object controls pass. Newer fork integration is
qualified separately; an initial preprocessor equivalence failure is retained.
[Source roots, measurements, acceptance and limits](bus-attributes.md).

Dedicated GPU NVTEST is still a serve-owner acceptance item. No GPU was accessed.
Other route/attribute roots remain inventoried. Cited raw artifacts are preserved;
publication uses a private worktree while other lanes have dirty files.

<a id="current-checkpoint-kobject-events-and-thermal-user-interfaces"></a>

## Previous checkpoint: kobject events and thermal user interfaces

Linux pin [`93cac5643adfe623614d82bc511ed888fc7013ff`](https://github.com/yunwei37/linux/commit/93cac5643adfe623614d82bc511ed888fc7013ff); NVIDIA
remains tested `194190ef8111df5b95eee594b8750afa2646b03f`.
The export is **26 core / 27 with KHO**, both applied cleanly to v6.18.57.
[Proof](notifications/series-application.json), [serving recipe](serving-rebase.md).

Three source commits remove generic kobject sysfs dispatch, uevent producers
and callback roots, thermal sysfs and unused user-threshold lists. Real object,
probe/notifier and thermal-control lifetimes remain. C/Rust stay **609 KiB**;
CPU Qwen TCP is **917 → 913 KiB**, sized symbols **14112 → 14007**. Built-in RM
falls **7225 → 7221 KiB**. Every cut passes six builds, KVM workers, actual
320-token/concurrency/lifetime serving and exact 2-MiB warm KHO.
The matched thermal probe passes cooling **0→1→0**, critical dispatch and exact
trip-window checks before/after. It is excluded from shipped images.
[Consumers, metrics and limits](notifications.md), [data](notifications/summary.json),
[public-pin/source proof](notifications/publication.json).

Route notifications and other attribute roots remain explicitly inventoried;
dedicated GPU NVTEST remains the serve-owner handoff. No GPU was accessed.

<a id="current-checkpoint-generic-netlink-consumers-acpi-events-and-diagnostics"></a>

## Previous checkpoint: Generic Netlink consumers, ACPI events and diagnostics

Linux rebuild pin:
[`c32c72bb350c2b291bf7e1928dfd46188e01a14e`](https://github.com/yunwei37/linux/commit/c32c72bb350c2b291bf7e1928dfd46188e01a14e).
NVIDIA remains tested `194190ef8111df5b95eee594b8750afa2646b03f`.
The export is **23 core patches / 24 with KHO**, both applied cleanly to
v6.18.57. [Proof](genl/series-application.json), [serving recipe](serving-rebase.md).

Three source commits remove netdev/TCP metrics presentation and the selected
virtio statistics-query root, ACPI userspace events, then the consumerless Generic
Netlink/policy units and remaining request/dump/ACK and socket-diagnostic roots.
TCP caches, page-pool lifecycle, socket destruction, the ACPI notifier chain and
critical thermal action remain. No panic, replacement stub or new option is added.
[Consumer evidence and full measurements](genl.md).

CPU C/Rust remain **609 KiB**; real CPU Qwen TCP falls
**929 → 917 KiB**, sized symbols
**14265 → 14112**.
Each cut passes six builds, five four-worker KVM cold boots, actual 320-token/
concurrency/lifetime acceptance and exact 2-MiB warm KHO. Normal-Linux object
controls and a PAGE_POOL=y kernel-only object control also pass.
[Three-stage data](genl/summary.json), [public-pin/source proof](genl/publication.json).

KHO costs CPU **4096 compressed / 2272 ELF bytes**,
RM **0 compressed / 2328 ELF bytes**.
The four historical serving symbols remain absent. Raw outgoing Netlink and
generic kobject sysfs are still explicitly inventoried; this is not a claim
that every frontend has gone. Dedicated GPU NVTEST remains the serve-owner
handoff, distinct from L1/DPS execution and the no-GPU fixture SKIP.

<a id="current-checkpoint-deviceclass-and-netlink-command-source-deletion"></a>

## Previous checkpoint: device/class and Netlink command source deletion

Linux rebuild pin:
[`0fdc1ad915600d46ac95ccf32e3032fd7a702f59`](https://github.com/yunwei37/linux/commit/0fdc1ad915600d46ac95ccf32e3032fd7a702f59).
NVIDIA stays at tested `194190ef8111df5b95eee594b8750afa2646b03f`.
The export is **20 core patches / 21 with KHO**, both cleanly applied to
v6.18.57. [Proof](dispatch/series-application.json), [serving recipe](serving-rebase.md).

Three source commits exclude device/class sysfs dispatch, Generic Netlink
receive/socket hooks, seven rtnetlink command tables and input entry bodies.
Compiler-unused closure excludes 168 additional static definitions. CPU C/Rust
remain **609 KiB**; real CPU Qwen TCP falls **961 -> 929 KiB**, with sized
symbols **14834 -> 14265**. [Source consumers and measurements](dispatch.md).

Each step passes builds, KVM workers, actual 320-token/concurrency/lifetime
acceptance and exact 2-MiB warm KHO. A concurrent GPU/CPU application update was
preserved and the combined CPU service tested again. Public-pin C boots with
the candidate ELF hash unchanged. KHO costs CPU **4 KiB compressed / 2272 ELF
bytes**, RM **0 compressed / 2360 ELF bytes**.
[Canonical combined service](dispatch/app-update/summary.json),
[three-step data](dispatch/summary.json), [source proof](dispatch/publication.json).

The four historical serving symbols remain absent. Dedicated GPU NVTEST PASS
is still the serve-owner handoff. Generic kobject sysfs and three remaining
Netlink-family callers are listed for further cuts; no complete frontend
removal or performance advantage is claimed.

<a id="current-checkpoint-controller-queries-and-busdriver-sysfs-controls"></a>

## Previous checkpoint: controller queries and bus/driver sysfs controls

Linux rebuild pin:
[`f152463669f2e3d20b6bdb814b33e6f65784d218`](https://github.com/yunwei37/linux/commit/f152463669f2e3d20b6bdb814b33e6f65784d218).
NVIDIA remains tested `194190ef8111df5b95eee594b8750afa2646b03f`.
The canonical export is **17 core patches / 18 with KHO**; both apply to
v6.18.57. [Series proof](controls/series-application.json),
[serving apply/rebase recipe](serving-rebase.md).

Two source commits remove Generic Netlink family/policy query callbacks and
bus/driver sysfs dispatch, bind/unbind and probe controls. Internal family
registration, automatic hardware probing and release remain. CPU C is still
**609 KiB**; real CPU Qwen TCP is **961 KiB**, with sized symbols
**14876 -> 14834**, active main-source positions **312166 -> 311683** and
full ELF **10310152 -> 10308384 bytes**.
[Consumers, source cuts and full measurements](controls.md).

Each step passes six builds, four-worker KVM cold boots, actual
320-token/concurrency/lifetime service acceptance and exact 2-MiB warm KHO.
The four historical serving symbols remain absent. KHO costs CPU
**4 KiB compressed / 2288 ELF bytes** and RM **0 compressed / 2360 ELF bytes**;
compression is not code size. [Data](controls/summary.json),
[published-pin proof](controls/publication.json).

The independent test lane has accepted the prior fifteen-patch checkpoint.
Dedicated NVTEST hardware PASS still belongs to the serve-owner handoff;
no GPU work was performed here. Rtnetlink/receive and other sysfs dispatch
remain listed explicitly, without a complete interface-removal or performance
claim.

<a id="current-checkpoint-event-input-and-thermal-management-removal"></a>

## Previous checkpoint: event input and thermal management removal

Linux rebuild pin:
[`4c53bcc1dbfc8f116e5aa8575247dc9e5b8ebac9`](https://github.com/yunwei37/linux/commit/4c53bcc1dbfc8f116e5aa8575247dc9e5b8ebac9).
NVIDIA stays at tested `194190ef8111df5b95eee594b8750afa2646b03f`.
The export is **15 core patches / 16 with KHO**, both cleanly applied to
v6.18.57. [Series proof](events/series-application.json),
[serving recipe](serving-rebase.md).

Two independently tested source commits remove synthetic-uevent sysfs input
and parsing, uevent Netlink receive/forwarding, socket addressing/public creation, and
Thermal Netlink management. Kernel Netlink creation and configured thermal
core/governor/sensor code stay. C remains **609 KiB**; real CPU Qwen TCP is
**961 KiB** (previously 965), sized symbols **14978 -> 14876**, active main-source
positions **313397 -> 312166**. [Consumers and measurements](events.md).

After each cut all six profiles build, four-worker cold boots, 320-token real
service/concurrency/lifetime checks and exact 2-MiB warm RAM handover pass.
The four historical serving symbols remain absent. Published-pin C is checked
again under KVM with the same ELF hash as the candidate. KHO costs **4 KiB
compressed** for CPU and RM; full ELF costs **2288 / 2360 bytes**, without
migration/rmap/LRU/CMA/user loader. [Data](events/summary.json),
[public-pin/source proof](events/publication.json).

Independent NVTEST hardware acceptance remains the GPU owner's handoff;
L1/RM hardware execution and the no-GPU fixture SKIP are distinguished.
Unused rtnetlink/controller/sysfs callbacks remain explicitly listed for
the next cuts. No complete user-interface closure or performance gain is claimed.

<a id="current-checkpoint-residual-vfsvma-formatting-source-cuts"></a>

## Previous checkpoint: residual VFS/VMA formatting source cuts

Linux rebuild pin:
[`eb321a69567c2e157e9da13af4b0cf80de6221fe`](https://github.com/yunwei37/linux/commit/eb321a69567c2e157e9da13af4b0cf80de6221fe).
NVIDIA remains the tested `194190ef8111df5b95eee594b8750afa2646b03f` pin;
parallel GPU branch advances are not silently treated as tested here.
The deletion manifest now exports **13 core patches / 14 with KHO**, both
cleanly applied to v6.18.57. [Series application](format/series-application.json).
The [serving apply/rebase recipe](serving-rebase.md) uses this pin and keeps the
serving owner's application source untouched.

Two independent source cuts exclude the `%pd`/`%pD` file/dentry formatters
(`0f92600c8`) and `%pGv` user-VMA flag formatting, its descriptor table and
`dump_vma` (`05ce6d169`). They were retained by generic printk dispatch, with no
file/dentry or user-VMA consumer in the kernel-only image. Physical-page/GFP
flag diagnostics remain in all six images. Ordinary Linux formatting remains
in the producer; no panic/tripwire or new config flag is added.
[Consumer and normal-build evidence](formatting.md).

| Profile | bzImage bytes | Full ELF bytes | Sized symbols |
| --- | ---: | ---: | ---: |
| CPU C | 623616 | 10987176 | 8849 |
| CPU Rust | 623616 | 10988416 | 8858 |
| CPU Qwen TCP service | 988160 | 10314808 | 14978 |
| Built-in RM, no firmware/GPU | 7398400 | 24931168 | 32873 |
| CPU KHO receiver | 627712 | 10989392 | 8895 |
| RM KHO receiver, no firmware/GPU | 7398400 | 24933448 | 32918 |

The C image remains **609 KiB**, CPU service **965 KiB**. Relative to the previous
checkpoint, C's full ELF decreases **1840 bytes**, sized symbols **8882 -> 8849**,
and active main-source positions **180189 -> 180124**. Bloat-o-meter reports
454 bytes of sized-symbol reduction for the VFS cut and another 808 for VMA
formatting/data. These are different measurements; compressed rounding masks
the C image reduction. No throughput or latency benefit is claimed.
[Before/after sizes, sections, hashes and source accounting](format/summary.json).

After **each** cut, C/Rust/RM/CPU-KHO/RM-KHO run four busy workers for at least
20 guest seconds at CPL 0/mm=none, exercise stop/return 37 and exit via QMP.
The full service repeats 320/320 tokens, four streams plus cancellation,
100 additional requests and final 115/115 admission/release with zero live
arenas. Both warm RAM handovers preserve the exact 2-MiB region/hash and pass.
[VFS-stage evidence](format/vfs/), [VMA-stage evidence](format/vma/).
The published pin's C image is rebuilt and booted too. Its size, sections,
config and symbol counts match; build version/timestamp and ELF hash differ,
so byte identity is not claimed. [Public-pin check](format/public-cpu.json).

KHO now costs **4096 compressed bytes** for CPU and **0 additional compressed
bytes** for RM at this snapshot. RM KHO still adds **2280 full-ELF bytes and
45 sized symbols**; the zero compressed delta is a rounding/compression result,
not a free implementation or removal of restore work. The earlier +4-KiB RM
result below remains correct for its older pin. No migration/rmap/LRU/CMA or
userspace loader was added back.

The dedicated `modelos.nv_test=1` hardware store-test remains a serve-lane
handoff. Latest checked repository evidence still establishes shared L1/RM
execution, not its separate 1025-launch PASS. Run the bounded NVIDIA-fork
runner described below in the GPU owner's Workspace; record the exact pins,
firmware/image hashes and `MODELOS_NVTEST PASS launches=1025 ... cleanup=ok`
line. This lane used no GPU and left no owned guest running.

<a id="current-checkpoint-tcp-integration-and-unused-syscall-unit-removal"></a>

## Previous checkpoint: TCP integration and unused syscall-unit removal

This lane's published Linux rebuild snapshot is
[`a703ee7e56de6ee260e23066a8987b307987a487`](https://github.com/yunwei37/linux/commit/a703ee7e56de6ee260e23066a8987b307987a487).
The tested NVIDIA rebuild pin is `194190ef8111df5b95eee594b8750afa2646b03f`.
[Exact rebuild pins](../../kernel/sources.env),
[current apply/rebase recipe](serving-rebase.md), and
[method/consumer classification](network.md).
The independent network source commit is `80f07dc95126`; the unused
`kernel/sys.o` removal is `096922622e98`. The public manifest exports **11 core
commits or 12 with KHO**, both cleanly applied to v6.18.57.
No second implementation patch stack is maintained in ModelOS.
At the final **2026-11-01 22:04:50 UTC** ref check, concurrent lanes had advanced
Linux to `1b59a988b8a226ad01d96a8c72b1991fabefb293` (GPU timing) and NVIDIA to
`84953c21eafc8daa24fa341caa9627a98789aaaf` (opt-in kexec retention/FLR markers).
Those are observed live heads, not this lane's validated rebuild pins;
`kernel/sources.env` deliberately keeps the measured snapshots. The later
hardware/retention changes are not accepted by this CPU trim report.
[Ref observation](net/publication-refs.json).

The full fork preserves the concurrent CPU/GPU serving port, GPU graph and KHO
updates. The measured local sys.o checkpoint was `a27db9238`; its unpublished
one-file commit was normally rebased before push. The intervening public
changes affect only disabled L1 sources/Kconfig and export documentation;
all six measured profiles have MODELOS_L1 off. The syscall-unit patch is
identical. [Source-equivalence/provenance record](net/source-equivalence.json).
The published pin was also rebuilt and booted as C: its ELF is byte-identical
to the measured checkpoint. This establishes the CPU/Rust/RM/TCP/KHO source
handoff, not acceptance of the
concurrent GPU graph feature.

| Final measured profile | bzImage bytes | Full ELF bytes | Sized symbols |
| --- | ---: | ---: | ---: |
| CPU C | 623616 (609 KiB) | 10989016 | 8882 |
| CPU Rust, system Rust 1.85.1 | 623616 (609 KiB) | 10990256 | 8891 |
| CPU Qwen TCP service | 988160 (965 KiB) | 10314912 | 14981 |
| Built-in NVIDIA RM, no firmware/GPU | 7398400 | 24933008 | 32906 |
| CPU KHO receiver | 627712 | 10991240 | 8928 |
| NVIDIA KHO receiver, no firmware/GPU | 7402496 | 24935288 | 32951 |

[Hashes, ELF sections, configs and summary](net/final-summary.json),
[full serving measurement](net/final-serving-measure.json),
[CPU inputs](net/final-cpu-inputs.json),
[network inputs](net/final-serving-inputs.json), and
[NVIDIA inputs](net/final-nvidia-inputs.json).
Archive object bytes include IR/metadata and are not resident code size.
All measured entry audits and forbidden symbol families pass, including
`do_mmap`, `handle_mm_fault`, `start_thread` and `user_mode_thread` absent.

The network cut removes socket files/fds/sockfs, user ioctl/poll/splice,
user netlink endpoints, SCM rights/credentials, user iterators/GUP/zero-copy
pinning and user checksum-copy branches. It keeps real TCP, kernel buffers,
static IP/route configuration and actual virtio ethtool/RSS callbacks.
[Thirty object relocation references](net/consumer-references.json) distinguish
consumers from misleading names: `ip_auto_config` really needs `devinet_ioctl`
and `ip_rt_ioctl` with kernel structures. Socket storage has RCU lifetime and
some inode-shaped identity fields, with no inode/file/mount implementation.

C/Rust/RM/KHO cold boots each run four busy CPL-0/mm-none workers, exercise
stop/return 37 and quit through QMP. The full TCP service passed **320/320
tokens**, four concurrent streams plus a fifth cancellation, 100 additional
requests, zero-budget rejection and final **115 admitted/115 released,
active/live/arena bytes = 0/0/0**. All workers progress and sampled userspace
tasks remain zero. [Canonical client results](net/final-serving-result.json),
[console excerpt](net/final-serving-boot-excerpt.log),
[runner/teardown](net/final-serving-runner.json).
This is a temporary Pod-loopback CPU evaluation, not a deployed service or a
controlled rate benchmark. All owned guests exited; no GPU/host/cluster action
was taken.

KHO still adds **4096 compressed bytes** in both CPU and NVIDIA configurations.
The post-removal warm test preserves the exact 2-MiB region at
`0x13ba00000`, FNV32 `6f9c9dc5`, changes kho_boot 0 -> 1, then runs four busy
workers and exits cleanly. [Warm log](net/final-kho-warm.log).
No migration/rmap/LRU/CMA or outgoing loader is restored.

The shared changed-network-unit preprocessor comparison removes **4066 active
main-source positions** (44791 -> 40725); dropping the unused syscall/prctl/
UID-sysctl compilation unit removes another **592** from the CPU profile
(180781 -> 180189). These are defined source-input metrics, not resident LOC.
The public fork's imported alternatives/SMP-lock metadata GC independently
reduces retained code: it accounts for the extra 20-KiB CPU reduction from the
previous 629-KiB checkpoint; do not attribute that to sys.o alone.
An LLD 19.1.7 extended-index edge was reproduced during the RM integration;
modpost correctly rejected its malformed section link. The justified sys.o
removal moves the tested RM artifact to 65269 sections, and RM plus KHO also
builds. No ELF header or validator was bypassed. [Details](network.md).

Kernel scheduling/kthreads, wait queues/workqueues, RCU, kernel page tables,
page allocation/vmap, IRQ/APIC, timers and SMP still have consumers. RM needs
PCI/DMA, firmware and kernel synchronization. Generic task/credential anchors
remain kernel data, not user processes or user VMAs. No tripwire was added.
L1/GPU TCP validates the shared RM bridge; the distinct `modelos.nv_test=1`
1025-launch entry still has no owner-published hardware PASS log. Its exact
bounded serve-lane runner/expected output remains below. Hardware acceptance
of that entry remains pending; this lane does not access the GPU Workspace.

## Previous checkpoint: d2d392a2e reusable series and source cuts

Current public Linux head: `d2d392a2e8caff8ce42baa29c460f75d9aba5ed4`;
runtime source removal: `9ecd8efd56dc52aec84140c4af86d92f579d70e7`.
NVIDIA remains `194190ef8111df5b95eee594b8750afa2646b03f`. The branch preserves
parallel L1 application updates. The [serving rebase/apply recipe](serving-rebase.md)
records all four retained serving symbols, exact call/metadata references,
three application merge points and independently checked prefix equivalence.
The public export tool produces **nine core patches or ten with KHO**, cleanly
applied on v6.18.57; no duplicate implementation patch stack is maintained here.
The serving lane still owns the actual payload port and serving acceptance;
no newly rebuilt TCP-serving image is claimed by this lane.
A temporary GCC build of the rebased payload now reaches final link and
exposes the precise socket/kvec/checksum integration closure; see the linked
recipe and errors. Its temporary source overlay was fully restored.

The remaining-source pass excludes syscall-frame inspection (`lib/syscall.o`),
FPU user-return/signal reset/exec-flush bodies, non-kthread FPU inheritance,
user TSC/CPUID prctl/exec policy, and orphaned user MM/vfork/clone3/unshare/OOM
helpers in fork.c. These bodies are **preprocessor-excluded for the kernel-only
specialization**, rather than merely left to the optimizer or replaced by
panics. Ordinary Linux branches remain available for the pre-handover producer.
The actual kernel FPU begin/end, kernel context storage, scheduler/kthreads,
kernel page tables and physical/vmap/DMA/PCI/IRQ mechanisms remain consumers.

| Latest measured profile | bzImage bytes | Full ELF bytes | Sized symbols |
| --- | ---: | ---: | ---: |
| CPU C | 644096 | 11001896 | 9169 |
| CPU Rust (system Rust 1.85.1) | 644096 | 11013200 | 9349 |
| Built-in NVIDIA RM, no firmware/GPU | 7414784 | 24945408 | 33182 |
| CPU KHO receiver | 648192 | 11004160 | 9214 |
| NVIDIA KHO receiver, no firmware/GPU | 7418880 | 24947624 | 33226 |

The C control before this pass was 644096/11002312 bytes and 9178 symbols:
**-9 symbols, -1768 ELF text bytes, -416 full-ELF bytes**, unchanged bzImage
rounding. CPU/Rust compressed images remain **629 KiB**, 95.52% below the
recorded defconfig size. Preprocessed active main-source positions decrease
**181323 → 180781 (-542)**: FPU core -75, x86 process -111, fork -312,
lib/syscall -44. [Per-file accounting and definition](continuation/active-source-lines.json).
Headers and later linker discard are excluded from that LOC definition;
Rust is counted as full input. It is CPU-main-source accounting, not all native
NVIDIA RM input: the unchanged RM source/object inventory remains in the earlier
inventory section. Raw preprocessor runs have zero errors.

The minimal KHO receiver adds **4096 compressed bytes** to both CPU and NVIDIA
profiles. CPU full ELF +2264 bytes/+45 symbols; NVIDIA +2216/+44. The shared
[kho-receiver.fragment](../../kernel/configs/kho-receiver.fragment) explicitly
keeps KASLR off for this comparison. Merely enabling RELOCATABLE and accepting
new defaults enabled RANDOMIZE_BASE/RANDOMIZE_MEMORY in an exploratory GPU
build: it grew 106496 compressed bytes and generated a 413636-byte relocation
table. Those randomization options are not needed to receive KHO state.
The minimum profile avoids that separate cost; no rmap/LRU/migration/CMA or
outgoing file-loader body is restored.

All four latest C/Rust/RM/KHO-RM cold profiles passed 30-second four-vCPU KVM
boots, stop/return 37 and four 20-second busy reports at CPL 0/mm=none, then
QMP quit. Every measured ELF has empty forbidden-symbol families and the common
user-entry audit passes. Both RM variants exercised the actual opt-in cubin
parser then **SKIP no selected GPU**; no hardware PASS is inferred. A warm
2-MiB named-region handover was repeated after the new source cuts and again
passed, including `kho_boot=1`, exact bytes/hash/address, four workers and clean
VM exit. [Latest evidence](continuation/): metrics, entry audits, build excerpts,
cold consoles, series application and [warm recheck](continuation/warm-recheck.log).
Builds use Clang 19.1.7, system Rust 1.85.1, four build jobs; guests use four
vCPUs and 1 GiB for cold boots/4 GiB for the RAM handover. Firmware and model
weights are excluded from the absolute image sizes above.

Names alone do not identify removable user execution. `fpstate_init_user`
initializes the register image that kernel FPU users also need;
`set_user_nice` is called by kernel-thread scheduling;
`native_flush_tlb_one_user` is used for kernel page-table/TLB operations.
The initial credential/namespace anchors and empty signal/task bookkeeping
still back kernel execution objects; they do not provide ELF execution, a user
VMA tree, queued user signal delivery or a CPL-3 entry. Removing their shared
fields requires replacing the actual kernel API consumers, not relabeling a
live dependency as dead. The static audit is a specified symbol/instruction
check, not proof that every generic Linux data field is minimal.

Hardware ownership remains unchanged. L1 validates the shared RM bridge on the
5090, but its NVIDIA pin is `3751c479`; the distinct `modelos.nv_test=1` store
entry introduced later still needs the serve lane's recorded hardware run.
The exact runner/expected 1025-launch result remain below. Only modelos-dev
was accessed here; no GPU, VFIO Workspace, host or cluster operation was used.

## KHO receiver integration (2026-11-01)

The former KHO final-link failure is resolved by Linux fork commit
`ce804470d` (on top of the serve lane's `f929f7155`). Build public
`modelos_kho_defconfig`, or use ModelOS profile `modelos-kho-receiver`.
`CONFIG_KEXEC_HANDOVER_RECEIVER=y` retains the v6.18.57 incoming `kho-v1`
FDT, early scratch-only allocation, page deserialization/restore APIs and named
reservation revival. It selects RELOCATABLE; KEXEC/KEXEC_FILE/DEBUGFS, CMA,
COMPACTION and MIGRATION stay off. Scratch becomes ordinary unmovable kernel
memory; outgoing serialization/finalization/kexec loading is excluded from the
source. No rmap, user VMA/fault/COW, LRU, VFS or user-copy implementation was
added back. The old unresolved-symbol list came from the outgoing file loader
and CMA/migration branches, not a requirement of this receive-only path.

| Same-source CPU control vs receiver | Control | Receiver | Difference |
| --- | ---: | ---: | ---: |
| bzImage bytes | 644096 | 648192 | +4096 |
| Complete ELF bytes | 11002312 | 11004560 | +2248 |
| Sized symbols | 9178 | 9223 | +45 |
| ELF text bytes | 3214994 | 3222869 | +7875 |
| ELF data bytes | 1376964 | 1377948 | +984 |
| ELF bss bytes | 884736 | 880640 | -4096 (alignment) |

Costs include relocatable loading, libfdt reading and memblock scratch support;
no driver/firmware/test probe is included. [Control metrics](kho/control-measure.json),
[receiver metrics](kho/receiver-measure.json), [entry audit](kho/receiver-entry.json)
and [cold KVM boot](kho/cold-boot.log) retain the measurements. This is one shared-
host configuration, not a general KHO performance claim.

A **real RAM-only warm handover passed**, ordinary Linux producer to the trimmed
receiver: `kho_boot=0` then `1`, physical `0x13ba00000` on both sides, all
2,097,152 bytes checked and FNV32 `6f9c9dc5` on both. The receiver had no initrd
or user init, then ran four bound CPL-0/mm-none workers for 20 seconds and
returned 37 from the lifecycle probe. QMP quit, QEMU exit 0.
[Full console](kho/warm-boot.log) and [hashes/result](kho/warm-result.json).
The receiver verification initcall is linked only into the separate test image;
the measured production receiver has no probe. The test never writes the warm
pattern, so a missing KHO boot cannot silently initialize a passing result.

The source check also exposed a misplaced old `#ifndef` inside the alternative
clone syscall signatures. Commit `b4a80d1a3` moves it outside those alternatives:
normal Linux's clone syscall links again; kernel-only builds still compile it
out. The ordinary producer now builds and boots, exercising that compatibility
path as well as KHO's unchanged producer mode.

### Recipe for the kexec lane

Use a clean checkout at `ce804470d` or a later descendant (do not overwrite
another lane's dirty tree). Build and merge this receive-side profile instead
of `serve/gpu-kexec/kho.config`, which intentionally describes the producer:

```sh
make -C "$LINUX" O="$OUT" LLVM=1 modelos_kho_defconfig
make -C "$LINUX" O="$OUT" LLVM=1 -j4 bzImage vmlinux
# Receiver command line, with the SAME name/size/alignment as the producer:
# console=ttyS0 kho=on reserve_mem=2M:4096:modelos-image
```

For a GPU receiver, start from `modelos_nvidia_defconfig`, enable
KEXEC_HANDOVER and KEXEC_HANDOVER_RECEIVER, and explicitly disable KEXEC,
KEXEC_FILE, KEXEC_HANDOVER_DEBUG/DEBUGFS, DEBUG_FS, CMA, COMPACTION and MIGRATION;
run olddefconfig and inspect the resolved config. Keep that lane's matching
built-in firmware and L1 payload integration. This test does not qualify GPU
shutdown/reinitialization, GSP/RM-context adoption, vmalloc payload restoration
or first-token timing.

The reproduction harness is [kernel/kho/test.sh](../../kernel/kho/test.sh),
with a guest-only producer loader and shared continuity checker. It expects
an already built normal producer at `/workspaces/build/modelos-kho-producer`
and this receiver at `/workspaces/build/modelos-kho-receiver`; four build jobs,
one four-vCPU/4-GiB VM, no network or VFIO. It temporarily links the receiver
checker, restores the source files, builds a producer-only module and initrd,
and controls its own VM by QMP. The producer uses the same fork with MODELOS
disabled and ordinary KEXEC/KEXEC_FILE/KEXEC_HANDOVER/DEBUGFS enabled. See the
resolved producer config kept with the evidence. No Workspace/host kexec occurs.

## Runnable direct RM test and serve-lane handoff

The submission module is now a complete, opt-in built-in SM120 **store test**,
with device/subdevice, RM-owned VA, TSG/context share, GPFIFO/USERD/error
notifier, owned code/data memory, real cubin parsing, complete QMD construction,
MMIO submission, completion/ring-drain checks and checked cleanup. It no longer
requires a caller-supplied QMD template or resource manifest for this fixture.
No libcuda, ioctl transport, UVM or CPU user process is used in the target.

The original store-test publication checkpoint used Linux `870b4eab27eb8d726f3816d4bd962e2dab112f42` and NVIDIA `194190ef8111df5b95eee594b8750afa2646b03f`. The GPU
implementation commit is `9fddf51dab9d654844b493a7d3ce8c8e41136c06`; subsequent
driver commits change documentation/the host-side runner, not GPU kernel code.
The image measurements in this subsection describe that original store-test
checkpoint; the latest continuation table above records subsequent Linux cuts.
The final pin-based rebuild produced the **same vmlinux SHA-256** as the tested
image: `fcd51982074173f3ae9150d771178a12329c28bd4e92c066b9bbbd824ffeb894`. Its bzImage is 7,414,784 bytes and full ELF
24,945,816 bytes (33,191 sized symbols: +12 symbols/+432 ELF bytes over the
trim checkpoint below; compressed image size unchanged). The public `modelos_nvidia_defconfig` resolves
identically to the measured ModelOS GPU profile.

**Hardware follow-up (2026-11-01):** the serve lane's [L1 report](../gpu-serve/l1.md)
records 320/320 Qwen3-0.6B tokens matching the reference in a real RTX 5090
kernel-only guest. Its builder pins NVIDIA `3751c47901dccc668830e38f8970c06788a4e314`
and Linux `f929f7155e173f59f50f889d69af499f7f4f8683`. That validates the shared
direct RM bridge and the L1 consumer. It does **not** execute the separate
`modelos.nv_test=1` store-test implementation introduced in `9fddf51d` and pinned
here at `194190ef`. No `MODELOS_NVTEST PASS launches=1025` hardware log is
present in the L1 evidence. The serve lane should run the exact bounded runner
below in its GPU Workspace and return the full serial log/manifest; this trim
lane has not accessed that Workspace or GPU. Until that evidence arrives,
this particular entry's hardware result remains **pending**, not inferred
from the L1 workload success.

**Hardware acceptance is pending.** What passed here: offline ptxas 12.9.86
assembly (8 registers, 256 bytes code, parameter base `0x380`, no stack/spill),
actual kernel cubin parsing plus truncated-input rejection, default-disabled
and explicitly enabled no-GPU KVM boots, four busy workers and kthread exit.
The opt-in run reports `fixture PASS` then `SKIP no selected GPU`; this is not
a GPU PASS. Both 30-second runs quit by QMP, all workers reach 20-second
CPL-0/mm-none reports, and the ELF user-entry/family audits remain empty.

Evidence: [build](forks/nvtest-build.log), [default boot](forks/nvtest-default-boot.log),
[opt-in no-GPU boot](forks/nvtest-no-gpu-boot.log),
[entry audit](forks/nvtest-entry.json), [ELF metrics](forks/nvtest-measure.json),
and [hardware runner dry-run](forks/nvtest-runner-dry-run.json). The runner was
not launched with devices: --dry-run performs no device inspection or QEMU.
Only `modelos-dev` was used; the assigned GPU and `modelos-vfio` Workspace were
not accessed by this lane.

The authoritative public implementation/instructions are
[README.modelos.md](https://github.com/yunwei37/open-gpu-kernel-modules/blob/194190ef8111df5b95eee594b8750afa2646b03f/kernel-open/nvidia/README.modelos.md),
[modelos-submit.c](https://github.com/yunwei37/open-gpu-kernel-modules/blob/194190ef8111df5b95eee594b8750afa2646b03f/kernel-open/nvidia/modelos-submit.c)
and [the host runner](https://github.com/yunwei37/open-gpu-kernel-modules/blob/194190ef8111df5b95eee594b8750afa2646b03f/kernel-open/nvidia/run-modelos-test.py).
The component calls RM directly through seven `modelos_rm_*` methods, including
explicit CPU/GPU unmaps. It waits for PCI probes and balances the adapter
reference. A failed completion/drain/cleanup quarantines DMA resources and
blocks reuse until the owning guest/device is reset, rather than freeing
potentially in-flight memory.

### Exactly what the serve lane should run

Run these steps **only in `yunwei356/modelos-vfio` on g485**, under that lane's
GPU ownership. This lane has not run them. Set `LINUX` and `NV` to clean,
serve-owned checkouts of the two public forks, `OUT` to that lane's output
folder, `FW` to matching 615.78.08 uncompressed firmware, and `PTXAS` to its
SM120 assembler. Preserve active/dirty checkouts rather than resetting them.

```sh
git -C "$LINUX" fetch https://github.com/yunwei37/linux.git modelos/v6.18.57
git -C "$LINUX" checkout eb321a69567c2e157e9da13af4b0cf80de6221fe
git -C "$NV" fetch https://github.com/yunwei37/open-gpu-kernel-modules.git modelos/615.78.08
git -C "$NV" checkout 194190ef8111df5b95eee594b8750afa2646b03f
export PTXAS
# The same 615.78.08 package must provide both; no guest filesystem fallback.
test -f "$FW/nvidia/615.78.08/gsp_ga10x.bin"
test -f "$FW/nvidia/615.78.08/ucodes_ga10x.bin"
make -C "$NV" -j4 kernel-open/nvidia/nv-kernel.o_binary
# Create only if absent; otherwise verify this exact integration target.
if [ ! -e "$LINUX/drivers/modelos-nvidia" ]; then
  ln -s "$(realpath "$NV/kernel-open")" "$LINUX/drivers/modelos-nvidia"
fi
test "$(readlink -f "$LINUX/drivers/modelos-nvidia")" = "$(realpath "$NV/kernel-open")"
make -C "$LINUX" O="$OUT" LLVM=1 modelos_nvidia_defconfig
"$LINUX/scripts/config" --file "$OUT/.config" \
  --set-str EXTRA_FIRMWARE_DIR "$FW" \
  --set-str EXTRA_FIRMWARE 'nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin'
make -C "$LINUX" O="$OUT" LLVM=1 olddefconfig
make -C "$LINUX" O="$OUT" LLVM=1 PTXAS="$PTXAS" -j4 bzImage
python3 "$NV/kernel-open/nvidia/run-modelos-test.py" \
  --kernel "$OUT/arch/x86/boot/bzImage" \
  --log /workspaces/logs/gpu-serve/modelos-rm-test.log \
  --lock /workspaces/gpu.lock \
  --block-marker /workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT \
  --device 0000:02:00.0 --device 0000:02:00.1 \
  --device 0000:00:0d.0 --device 0000:00:0d.2
```

Those device BDFs and the shared lock/block marker come from the serve lane's
existing `serve/gpu/run-reference.py` and wrapper, read as source only. The new
runner keeps KVM/Q35, host physical bits and the 128-GiB PCI aperture, but uses
**4 GiB/four vCPUs**, no initramfs, disks or network. It refuses busy/blocked
ownership and devices not already assigned to vfio-pci; it never binds, resets
or recovers a host device. After its own VM exits it compares device
identity/driver state and blocks further GPU work if they changed. Preserve
any existing owner recovery requirement; this is not authority to bypass it.

The boot entry is `modelos.nv_test=1 modelos.nv_gpu=0`. A kernel caller can use
`modelos_nv_test_run(index)` from `modelos-submit.h`. The runner requires this
**expected, not yet observed** hardware line, then four busy CPL-0/mm-none
workers, clean VM exit and unchanged device identity/driver:

```text
MODELOS_NVTEST PASS launches=1025 wraps=1 output=0x4d4f534b completion=1025 cleanup=ok cpl=0 mm=none
```

For each launch the CPU resets the output to a nonpassing sentinel, the GPU store kernel
writes the output, and a QMD release writes a unique completion sequence.
GPGet must catch GPPut before reuse; 1,025 launches wrap the 1,024-entry ring.
No CPU path writes a passing output/completion. Any FAIL/TIMEOUT/BAD_OUTPUT/
QUARANTINED/SKIP, RM/firmware/channel error, or changed device state fails the
hardware test. Retain full logs, both SHAs, config/image/firmware hashes and
ptxas/cubin metadata; repeat on a fresh owner-controlled guest/device reset.

This is a bounded SM120 bring-up test, not arbitrary cubin linking or GPU LLM
serving. Runtime relocations, extra constant banks and nonzero user-declared
stack/local/shared requirements are rejected. The GPU code is compiled on the
build machine and loaded by the kernel; a general in-kernel load-time compiler
is still separate work. Quotes 32–35's L1/L2 replay and Linux-first/kexec
experiments remain the serve lane's hardware work: this cold-init test neither
replays old RM pointers nor establishes preserved-state handoff.

<a id="public-fork-publication"></a>

## Public fork publication (quote 30)

The canonical source branches are public and were pushed without force:

| Repository / branch | Validated rebuild snapshot | Upstream base |
| --- | --- | --- |
| [yunwei37/linux — modelos/v6.18.57](https://github.com/yunwei37/linux/tree/modelos/v6.18.57) | `eb321a69567c2e157e9da13af4b0cf80de6221fe` | `2ff600d29ee478d0a8d46ef8a58afb5e038fe692` (v6.18.57) |
| [yunwei37/open-gpu-kernel-modules — modelos/615.78.08](https://github.com/yunwei37/open-gpu-kernel-modules/tree/modelos/615.78.08) | `194190ef8111df5b95eee594b8750afa2646b03f` | `1a82fbfda8f321b056eb3568850f9316c5e465c5` (615.78.08) |

The current Linux manifest has thirteen ordered source-specialization commits plus optional KHO, public
minimal configurations/documentation and a test-entry pointer. The driver
branch contains the modified kernel OS boundary, seven-method RM bridge,
self-contained SM120 kernel test and bounded VFIO acceptance runner. Linux history was fetched through v6.18, shared with the public
fork; NVIDIA history reaches shared ancestor
`61dcc93722ecb418bb5f2e00923f05b4b8051dd1`. No history was rewritten.

`kernel/sources.env` is the build pin. The numbered patch stack and duplicate
submission C file were removed from this repository; Git history retains the
historical experiments. `kernel/patches/README.md` points at the forks and
serve-lane patches remain untouched. The build helpers now check the fork
pins and never overwrite source with a second patch/copy implementation.

To rebuild from the public forks without applying ModelOS patches:

```sh
git clone --branch modelos/v6.18.57 https://github.com/yunwei37/linux.git linux
git -C linux checkout d2d392a2e8caff8ce42baa29c460f75d9aba5ed4
git clone --branch modelos/615.78.08 https://github.com/yunwei37/open-gpu-kernel-modules.git nvidia
git -C nvidia checkout 194190ef8111df5b95eee594b8750afa2646b03f
export PTXAS=/absolute/path/to/ptxas  # SM120 support; tested CUDA 12.9.86
make -C nvidia -j4 kernel-open/nvidia/nv-kernel.o_binary
ln -s "$(realpath nvidia/kernel-open)" linux/drivers/modelos-nvidia
make -C linux O=/workspaces/build/from-forks LLVM=1 modelos_nvidia_defconfig
make -C linux O=/workspaces/build/from-forks LLVM=1 -j4 bzImage
# CPU-only alternatives: modelos_cpu_defconfig / modelos_rust_defconfig.
```

The ModelOS helpers also rebuild the pinned branches with the existing full
profile configs. The remaining sections describe the historical patch-based
measurements; their old patch paths refer to the recorded ModelOS commits,
not to a second active implementation.

## Trim checkpoint before the runnable GPU test

At this checkpoint the C and Rust images booted in KVM with **no user init, initramfs,
CPU syscall ABI, exec/binfmt, user MM/VMA/fault/COW/rmap/swap, VFS, module
loader, queued POSIX signal delivery or usermode helpers**. Four bound busy
workers report CPL 0, `mm=none`; a real kthread stop/return test returns 37.
The final ELF has zero default user GDT descriptors and zero
SYSCALL/SYSENTER/SYSRET/SYSEXIT instructions. Kernel IRET remains for IRQ/NMI
return. No tripwire, transition counter or replacement user-entry panic stub
is included. This evidence concerns guest execution after kernel entry.

| Checkpoint profile | bzImage bytes | Complete vmlinux bytes | Sized symbols | Wall to ready, one KVM run |
| --- | ---: | ---: | ---: | ---: |
| modelos-trim-cpu | 644,096 | 11,002,304 | 9,178 | 0.402461 s |
| modelos-trim-cpu-rust | 644,096 | 11,013,600 | 9,358 | 0.455626 s |
| modelos-trim-nvidia-gpu | 7,414,784 | 24,945,384 | 33,179 | 0.728569 s |

Both CPU bzImages are **629 KiB**, 95.52% smaller than the recorded
14,369,792-byte defconfig image. This includes configuration, compiler and
compression effects; it is not a causal Rust/C performance comparison.
Complete ELF bytes include symbols/alignment and are not resident RAM.
All final boots use 1 GiB RAM/four vCPUs, run for 30 seconds (all workers reach
20-second busy reports), then quit through QMP. KVM timings on the shared
host vary; the historical baseline/tiny table records three-run medians.

The NVIDIA profile includes modified **615.78.08 RM built into vmlinux**,
without `/dev/nvidia*`, file operations, ioctl/mmap, procfs caps, UVM, libcuda
or CUDA user space. Typed direct RM operations and a cubin/QMD/GPFIFO
submission component compile and link. It enumerates GPU IDs, holds the
kernel adapter reference (`nvidia_dev_get`), maps device/subdevice instances,
then creates RM-owned resources; close balances that reference. At this initial checkpoint its initcall
printed that hardware validation was pending and executed no GPU operation.
**GPU initialization, DMA and launch remain unverified.** A load-time compiler,
resource-manifest extraction and architecture-validated QMD template are
integration work; this is not a GPU inference service.

[Current classification and call chains](trim/classification.md),
[direct RM sequence and dedicated bare-metal acceptance](trim/direct-rm.md),
[CPU metrics](trim/current-cpu-measure.json),
[Rust metrics](trim/current-rust-measure.json),
[NVIDIA metrics](trim/current-nvidia-measure.json),
[per-directory input sizes and core source inventory](trim/current-nvidia-groups.json),
[CPU boot](trim/current-cpu-boot.log), [Rust boot](trim/current-rust-boot.log),
[NVIDIA build](trim/current-nvidia-build.log) and [boot](trim/current-nvidia-boot.log).
The separate serving lane owns model-serving acceptance; this report covers
kernel trimming and the compile-checked GPU transport.

The following commands belong to the earlier trim checkpoint `d43a0bc`.
Current pinned GPU builds also need PTXAS as documented above. Those CPU
measurements used Clang/LLVM 19, system Rust 1.85.1 and bindgen 0.71.1:

```sh
JOBS=4 kernel/build.sh modelos-trim-cpu
BOOT_TIMEOUT=30 kernel/boot.sh modelos-trim-cpu
JOBS=4 kernel/build.sh modelos-trim-cpu-rust
BOOT_TIMEOUT=30 kernel/boot.sh modelos-trim-cpu-rust
JOBS=4 kernel/build.sh modelos-trim-nvidia-gpu
BOOT_TIMEOUT=30 kernel/boot.sh modelos-trim-nvidia-gpu
python3 kernel/audit-entry.py /workspaces/build/modelos-trim-cpu/vmlinux
python3 kernel/measure.py modelos-trim-cpu --preprocess
python3 kernel/inventory-groups.py modelos-trim-nvidia-gpu
```

Linux and NVIDIA trees stay outside the repository. Linux root patches are
ordered 0001–0007; the driver patch is under `kernel/patches/nvidia/`.
Historical profile measurements belong to their source checkpoints: source
entry deletion `7bc9d72`, user MM/VFS deletion `f9b27d5`, built-in RM `86e2a32`,
residual user copies/frames `2eefd82`, identity/queue/group deletion `a0f2399`.
Use the matching checkpoint to reproduce an old image; the current build
script applies the full ordered patch stack. No GPU, passthrough, host/node,
cluster or other Workspace changes were used. The serve lane's paths/tree
were preserved. The sections below retain the measured progression.

## Historical K2–K4 checkpoint (before source elimination)

The C and Rust kernel-only images boot under KVM without user space, init or
initramfs. They confirm guest ring 0, the kernel address space and four bound
workers. NVIDIA compute modules compile against a separate extended profile;
GPU hardware operation and model execution are unverified.

| Profile | bzImage bytes | Median wall to ready (3 runs) |
| --- | ---: | ---: |
| baseline | 14,369,792 | 1.001292 s |
| tiny | 1,360,896 | 0.624561 s |
| modelos | 1,115,136 | 0.587396 s |
| modelos-rust | 1,254,400 | 0.376736 s |

All four final profiles bring four CPUs online. Raw samples and image hashes
are in [measurements.tsv](measurements.tsv). These are warm-cache startup
measurements on a shared host, not evidence of inference acceleration or a
causal speedup from Rust. The C bzImage is about **1.06 MiB**, **92.24% smaller**
than this defconfig bzImage; compression and compiler settings also differ.
The body retains passing and failed trials so their boundaries remain auditable.

## K1: approach and primary sources

Start with `make tinyconfig`, add a small explicit fragment, run
`make olddefconfig`, and retain the resolved configuration. `tinyconfig` starts
from allnoconfig and applies size-oriented defaults; it is not a bootable VM
configuration by itself. `KCONFIG_ALLCONFIG=fragment make allnoconfig` is an
alternative that resolves dependencies around a miniconfig. Always inspect the
resolved values: requesting a symbol does not satisfy its dependencies.
See the [Kconfig documentation](https://docs.kernel.org/kbuild/kconfig.html)
and [upstream tiny fragment](https://github.com/torvalds/linux/blob/master/kernel/configs/tiny.config).

[Lupine Linux](https://github.com/hckuo2/Lupine-Linux) combines per-application
Kconfig specialization with Kernel Mode Linux (KML). Its example build merges
a common configuration with an application configuration. KML lets the
application execute privileged and replaces privilege transitions with direct
calls through a modified libc. It still loads an application from a rootfs;
it does not remove the scheduler or paging merely by using ring 0. Its
published tree targets Linux 4.0, so its old patch is not a drop-in patch for a
current stable kernel. See also the authors' [EuroSys 2020 paper](https://people.cs.vt.edu/djwillia/papers/eurosys20-lupine.pdf).

[UKL](https://github.com/unikernelLinux/ukl) modifies Linux and glibc and links
the application into the kernel image. The published build requires a partial
application link (`UKL.a`), kernel code model and no red zone; its README
targets the Linux 6.3 build prerequisites. It is an integration reference for
hosting existing libraries, not evidence that arbitrary proprietary CUDA
binaries can be linked into the kernel unchanged.

[virtme-ng](https://github.com/arighi/virtme-ng) automates kernel building and
QEMU boots using a virtualized view of the development system. It is useful
for baseline driver debugging, but its normal init and shared rootfs are user
space. Direct QEMU with a serial console and no disk/initrd provides a clearer
test of the ModelOS no-user-space path.

Upstream [`kernel_init()`](https://github.com/torvalds/linux/blob/master/init/main.c)
finishes initcalls, releases init memory, marks the system running and then
executes init. A built-in payload can instead start bound kthreads and keep
PID 1 asleep before the exec path. A late initcall alone is insufficient:
returning from it still reaches root mounting/init execution, and never
returning blocks normal init completion. The experiment will therefore use a
small guarded change to `kernel_init()` and skip root preparation in that
mode. PID 1 remains a kernel task: no user process does not mean no tasks.

For Rust, first run `make LLVM=1 rustavailable`, then enable `CONFIG_RUST`,
`CONFIG_SAMPLES`, `CONFIG_SAMPLES_RUST`, and a built-in
`CONFIG_SAMPLE_RUST_MINIMAL`. The [Rust quick start](https://docs.kernel.org/rust/quick-start.html)
documents the compiler, core sources and bindgen prerequisites. A C entry is
the first boot target; a Rust sample is an independent toolchain/initialization
check and does not itself implement request scheduling or inference.

## Scope and acceptance

The kernel lane changes only `kernel/` and `docs/kernel-trim/`. It preserves
the governing instructions, design and research lane. All compilation and VM
execution take place inside the existing Workspace. Guests use at most four
vCPUs and 4 GiB RAM; no GPU, device passthrough, host changes or module loading
on the development machine are involved. Each successful stage records the
exact source revision, resolved config, boot command, serial log and sizes.



## K2: baseline and measurement protocol

Linux `v6.18.57`, shallow clone commit
`2ff600d29ee478d0a8d46ef8a58afb5e038fe692`, passed
`git fsck --connectivity-only`. GCC 14.2.0 builds the C profiles. Sources stay
at `/workspaces/src/linux`; separate output directories are under
`/workspaces/build`. Debian 13 build prerequisites are `make gcc flex bison bc
libelf-dev libssl-dev`; QEMU, Python 3, cpio, gzip and static BusyBox support
the VM harness. No kernel or module is installed on the development machine.

```sh
kernel/build.sh baseline
kernel/make-initramfs.sh
kernel/boot.sh baseline
```

The guest is QEMU 10.0.13's `pc` machine, KVM with `-cpu host`, four vCPUs,
1 GiB RAM, serial output, and no disk/network/GPU. The baseline initramfs
contains only static BusyBox, an init script and a console device. PID 1
mounts proc, prints the ready marker and reboots. The boot script serializes
VM runs using a lock and provides QMP quit for kernel-only guests that idle.

Wall time is Python's monotonic clock from QEMU process creation to receipt of
the ready line. It includes firmware, decompression and console delivery, but
excludes compilation, helper transport and shutdown. Guest uptime is a
different clock. These three consecutive warm-cache functional boots on a
shared host are not a statistical performance study or model-serving result.

| Profile | bzImage bytes | vmlinux file bytes | text | data | bss |
| --- | ---: | ---: | ---: | ---: | ---: |
| x86_64_defconfig | 14,369,792 | 52,577,008 | 30,444,711 | 8,329,982 | 3,206,400 |

KVM wall times: **1.126755, 0.994878, 1.001292 seconds**; median **1.001292 s**.
Guest ready uptimes: 0.60, 0.57 and 0.62 s. The serial log is
[baseline-kvm.log](logs/baseline-kvm.log).

```text
[    0.000000] Hypervisor detected: KVM
MODELOS_BASELINE_READY uptime=0.60 1.14
VM_BOOT_WALL_SECONDS=1.126755
```

The first Workspace container could not run KVM:
`qemu:cpus_kick_thread: Permission denied`. TCG established functional boots
there; those times are excluded from KVM comparisons. The operator rebuilt
the same Workspace as privileged on lab with AppArmor unconfined. All results
above were remeasured there, with the preserved source and outputs. This lane
made no host, node, cluster or device policy changes.

## K3: tinyconfig reference with user space

`kernel/configs/tiny.config` is the resolved configuration, built with
`kernel/build.sh tiny` and booted using the same initramfs and harness as K2.
The construction starts from `make tinyconfig`, enables the following symbols
using `scripts/config`, then runs `make olddefconfig`:

| Added option | Purpose |
| --- | --- |
| `64BIT` | x86-64 target; tinyconfig initially selected 32-bit |
| `SMP`, `NR_CPUS=4`, `X86_MPPARSE` | CPU bring-up and legacy MP-table discovery without ACPI |
| `PRINTK`, `TTY`, `SERIAL_8250`, `SERIAL_8250_CONSOLE` | serial boot evidence |
| `PCI`, `VIRTIO_MENU`, `VIRTIO_PCI` | retained guest/device path; no virtio device is needed for this diskless boot |
| `HYPERVISOR_GUEST`, `PARAVIRT`, `KVM_GUEST` | KVM guest integration, rather than the host KVM hypervisor |
| `BINFMT_ELF`, `BINFMT_SCRIPT` | static BusyBox and the `/init` script; removed in K4 |
| `BLK_DEV_INITRD`, `RD_GZIP`, `PROC_FS` | gzip initramfs and ready uptime; removed in K4 |

`TTY` initially brought back `VT` by default, which selected input, keyboard
and mouse support. Resolving again with `VT`, `INPUT`, `SERIO`, `UNIX98_PTYS`,
`LEGACY_PTYS`, `SERIAL_8250_PCI`, `SERIAL_8250_LPSS`, `SERIAL_8250_MID` and
`X86_5LEVEL` disabled preserved the serial boot. PCI/virtio are deliberately
retained for the requested device-oriented profile, not claimed to be
necessary to print from a kernel-only payload.

| Profile | bzImage bytes | vmlinux file bytes | text | data | bss |
| --- | ---: | ---: | ---: | ---: | ---: |
| MPS-only trial (1 CPU online) | 1,131,520 | 10,766,984 | 4,252,004 | 1,621,304 | 700,416 |

KVM wall times: **0.479159, 0.467821, 0.479702 seconds**; median **0.479159 s**.
Guest ready uptimes: 0.10, 0.09 and 0.10 s. This initial MPS-only trial
only brought one CPU online, despite four configured vCPUs; see
[tiny-one-cpu-kvm.log](logs/tiny-one-cpu-kvm.log). The baseline uses gzip/performance
optimization, while tinyconfig uses XZ/size optimization; size differences
therefore include compression and compiler policy as well as removed features.

```text
[    0.000000] Hypervisor detected: KVM
MODELOS_BASELINE_READY uptime=0.10 0.00
VM_BOOT_WALL_SECONDS=0.479159
```

This is still a user-space reference, not the kernel-only payload.

### Four-CPU discovery correction

Checking `smp: Brought up` exposed that the initial MP-table-only kernel brought
up one CPU. Explicit QEMU socket/core topology and `-machine pc,acpi=off` both
still exposed only one CPU through that path. Enabling kernel `ACPI` allowed
MADT discovery and **four CPUs online**. ACPI AC/battery/button/video/fan/dock,
processor, thermal and sleep features were disabled; the final resolved config
is committed. `X86_MPPARSE` alone was insufficient in this environment.

| Final tiny reference (4 CPUs) | bzImage | vmlinux file | text | data | bss |
| --- | ---: | ---: | ---: | ---: | ---: |
| bytes | 1,360,896 | 13,114,168 | 4,703,121 | 1,801,472 | 622,592 |

Four-CPU KVM wall times: **0.672618, 0.624561, 0.600801 s**; median
**0.624561 s**. Guest ready uptimes: 0.21, 0.19 and 0.19 s. These are four-CPU trials; the
single-CPU trial retains its own CPU configuration. See the final
[tiny-kvm.log](logs/tiny-kvm.log). Boot attempts also now wait for the VM lock,
so concurrent build completions queue their boots instead of creating competing
guests or failing at a busy lock.

## K4: kernel-only C entry

```sh
kernel/build.sh modelos
kernel/boot.sh modelos
```

The guarded patch completes initcalls, async init and init-memory release,
marks the system running, and enters `modelos_enter()` instead of executing
init. It bypasses root preparation and initial console file descriptors.
There is **no user-space init, executable, root disk or initramfs**. PID 1
remains an internal kernel task and sleeps; exiting it would hit Linux's init
task invariant. One bound kthread per online CPU acknowledges startup and
then sleeps. This is a boot/runtime skeleton, not inference or a Request/Job
scheduler.

The final configuration disables `MULTIUSER`, `BINFMT_ELF`, `BINFMT_SCRIPT`,
`BLK_DEV_INITRD`, `PROC_FS`, `SYSFS`, `SHMEM`, `TMPFS`, `BLOCK`, `NET`,
`MODULES`, `POSIX_TIMERS`, `ADVISE_SYSCALLS`, `MEMBARRIER`, `FUTEX`, `EPOLL`,
`EVENTFD`, `SIGNALFD`, `TIMERFD`, `AIO`, `IO_URING`, `COREDUMP`,
`FILE_LOCKING`, `INOTIFY_USER` and `DNOTIFY`. Many were already off in the
tiny reference. The resolved config, rather than the requested list, is the
record of what was actually removed.

Further reduction disables `SCHED_MC_PRIO`, `CPU_FREQ`, `CPU_IDLE`, ACPI
processor policy and `PERF_EVENTS`. Disabling perf required source changes:
x86 otherwise selects it unconditionally. Hardware-breakpoint capability
and objects are gated together, ptrace debug-register operations become
unsupported without that capability, instruction decoding remains enabled
for exception/text-patching paths, and zero debug-register bookkeeping stays
for low-level context/exception handling. Direct includes and the LBR stub
type fix dependencies previously hidden by perf headers. The perf-only Intel
debug-store mapping is omitted. Normal non-ModelOS x86 configurations retain
their original perf selection.

The attempts established concrete dependencies: removing only the perf select
failed on hardware-breakpoint fields; removing that facility exposed ptrace
and header dependencies; linking then required the instruction decoder,
`cpu_dr7` and its restore plumbing. The final build has no unmet Kconfig
dependencies and boots with perf and CPU frequency/idle policies genuinely off.
`checkpatch.pl --no-signoff --no-tree` reports zero errors and one generic
MAINTAINERS warning for the new internal payload file.

| C kernel-only, 4 CPUs | bzImage | vmlinux file | text | data | bss |
| --- | ---: | ---: | ---: | ---: | ---: |
| bytes | 1,115,136 | 10,548,600 | 4,193,976 | 1,521,628 | 868,352 |

KVM wall times: **0.699060, 0.587396, 0.576968 s**; median **0.587396 s**.
All three passed the four-worker and CPL checks and ended with QMP quit.
See [modelos-kvm.log](logs/modelos-kvm.log). The kernel-only boot command
contains no `-initrd` and the payload does not execute an init program.

```text
modelos: MODELOS_PRIVILEGE cpl=0 cs=0x10 active_mm_init=1
modelos: worker cpu=0 actual_cpu=0 pid=38 mm=none online
modelos: worker cpu=1 actual_cpu=1 pid=39 mm=none online
modelos: worker cpu=2 actual_cpu=2 pid=40 mm=none online
modelos: worker cpu=3 actual_cpu=3 pid=41 mm=none online
modelos: MODELOS_READY workers=4 pid=1 pid1_mm=none
VM_QMP_QUIT
```

### What this removes, and what remains

The payload runs in ring 0 with `current->mm == NULL` and the kernel's
`init_mm` active. No service process or per-process user address space is
created. Following operator quote 24, this is an architectural property;
zero Linux instructions on a serving core is not an acceptance requirement.

Linux's internal task structures, kernel clone, scheduler, kthreads,
workqueues, RCU, timers, IRQ/APIC, allocators and x86 page tables remain.
The workers themselves use those facilities, as do retained drivers. x86-64
requires paging; no user-space address space does not imply no MMU.

Optional syscall facilities are off, but **core syscall implementations and
VFS/process-MM code have not been deleted**. `nm` still finds `do_mmap`,
`kernel_clone`, `__x64_sys_read`, `vfs_read`, `schedule` and `vmalloc`.
The core objects and x86 syscall dispatch reference them, and boot/task/driver
initialization uses common fs/mm structures. There is no single Kconfig switch
to remove them. This lane does not claim that VMAs, rmap, page-cache code or
all POSIX implementations vanished from the linked binary. Eliminating these
requires a further source-level reachability and driver-interface redesign.
The current service-facing skeleton exposes none of those user abstractions;
model arenas, Request/Job ownership and GPU submission are still future work.

### Rust entry and built-in sample

`kernel/build.sh modelos-rust` chooses distro Clang/LLVM 19.1.7 and rustc
1.85.1, rust-src and bindgen 0.71.1. `make LLVM=1 rustavailable` passed.
The `/usr/bin` toolchain is selected explicitly because the container also has
a newer rustup toolchain. Enable `RUST`, `MODELOS_RUST`, `SAMPLES`,
`SAMPLES_RUST` and built-in `SAMPLE_RUST_MINIMAL` on the C configuration.

The new Rust module registers during initcalls. After initcalls and init-memory
release, `kernel_init()` calls its exported Rust entry, which prints a marker
and calls the existing C worker bridge. The standard built-in minimal sample
also initializes and allocates a small KVec. This proves a Rust-for-Linux
module and a post-initcall Rust entry work without user space; the worker
plumbing is still C, not a complete Rust model runtime.

| Rust kernel-only, 4 CPUs | bzImage | vmlinux file | text | data | bss |
| --- | ---: | ---: | ---: | ---: | ---: |
| bytes | 1,254,400 | 13,986,232 | 4,576,197 | 1,568,388 | 835,584 |

KVM wall times: **0.376736, 0.310160, 0.528566 s**; median **0.376736 s**. All three reached the Rust marker, ring 0 and four workers, then exited by QMP. See [modelos-rust-kvm.log](logs/modelos-rust-kvm.log). The compiler changes from GCC to Clang, so the size delta does not isolate Rust overhead.

```text
modelos_rust: ModelOS Rust module registered
rust_minimal: Rust minimal sample (init)
rust_minimal: Am I built-in? true
modelos_rust: MODELOS_RUST_ENTRY after_initcalls=1
modelos: MODELOS_PRIVILEGE cpl=0 cs=0x10 active_mm_init=1
modelos: MODELOS_READY workers=4 pid=1 pid1_mm=none
```

## K5: retained-subsystem inventory

`python3 kernel/inventory.py modelos` reads thin-archive members, deduplicates
objects, runs GNU `size` on each, and finds the selected translation units from
their Kbuild `.cmd` files. The figures below are pre-link text/data/bss bytes.
Full source-file line counts include comments, blank lines and inactive
preprocessor branches; headers and generated sources are excluded. They are
an input-size proxy, not a count of live instructions or semantic mechanisms.

| Directory/archive | Objects | text | data | bss | Source files | Source lines |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arch/x86 | 141 | 349,648 | 489,388 | 92,263 | 137 | 79,578 |
| arch/x86/lib/lib.a | 26 | 50,721 | 136 | 4 | 26 | 5,659 |
| drivers | 322 | 940,924 | 56,866 | 9,010 | 322 | 215,398 |
| fs | 48 | 238,862 | 7,371 | 10,436 | 48 | 56,029 |
| init | 7 | 11,335 | 11,005 | 73 | 7 | 2,826 |
| kernel | 105 | 438,355 | 517,813 | 145,806 | 105 | 127,567 |
| lib | 65 | 107,604 | 11,376 | 24 | 65 | 22,023 |
| lib/lib.a | 35 | 90,961 | 2,142 | 192 | 35 | 23,954 |
| mm | 56 | 297,210 | 27,792 | 8,143 | 56 | 103,564 |
| security | 2 | 3,002 | 16 | 8 | 2 | 1,575 |

The built-in rows select 742 C/assembly source files totaling 608,560 lines in
the current patched tree. The two `lib.a` rows separately count compiled
library members; the linker may only take a subset. Object sums and final ELF
sections differ due to library selection, linker layout and alignment. See
[raw object inventory](inventory/modelos-objects.tsv) and
[ELF sections](inventory/modelos-sections.txt). These are not runtime RAM
measurements; stacks, allocators, firmware and device allocations add memory.

`scripts/bloat-o-meter baseline/vmlinux modelos/vmlinux` reports aggregated
symbol bytes **23,598,525 -> 3,743,954 (-84.13%)**. This metric excludes some
symbol classes and alignment and differs from both image file size and ELF
section totals. A concise excerpt is in
[bloat-baseline-modelos.txt](inventory/bloat-baseline-modelos.txt).

| Retained subsystem | Reason in this prototype |
| --- | --- |
| x86 entry, page tables, exception handling and instruction decoder | long mode, faults and runtime text patching; no user `mm` does not remove these mechanisms |
| scheduler, task structures and kernel clone | start, bind and sleep workers and driver threads |
| kthreads, workqueues, RCU, locks, IRQ/APIC and timers | asynchronous kernel/driver execution and synchronization |
| page/slab/per-CPU/vmalloc allocators and core mm | task stacks, driver allocations and mappings; process-MM implementation still compiled |
| core VFS, ramfs, inode/dentry and file structures | Linux boot/task/driver plumbing and unconditional fs objects; external rootfs and executable loaders are absent |
| ACPI, PCI and driver core | four-CPU discovery in this VM and retained device enumeration |
| 8250 serial and virtio/PCI support | console evidence and the explicitly requested guest/device path |
| small capability/security and support libraries | credentials and common kernel helpers, even with `MULTIUSER=n` |

The experiment therefore proves kernel-only execution and substantial
specialization, not deletion of every implementation related to processes,
VMAs or POSIX. Further pruning should follow the chosen GPU API rather than
discarding interfaces the driver immediately needs back.

### NVIDIA compute-module build, without hardware

NVIDIA open modules are pinned to tag `615.78.08`, commit
`1a82fbfda8f321b056eb3568850f9316c5e465c5`, outside this repository at
`/workspaces/src/open-gpu-kernel-modules`. The driver source is unmodified.
Only the compute-relevant `nvidia` and `nvidia-uvm` modules are built;
modeset, DRM, peermem and vGPU/VFIO are not part of this test.

```sh
kernel/build.sh modelos-gpu
JOBS=2 kernel/nvidia-build.sh modelos-gpu
```

The wrapper builds kernel module exports, uses NVIDIA's source build for its
OS-agnostic RM object, and builds `kernel-open/` against the exact source and
output directories. It cleans the configuration-specific interface objects
and conftests before rebuilding. This matters: incremental reuse from the
earlier no-firmware configuration left `nv_get_firmware()` as a return-NULL
stub even after enabling the loader. The clean final build instead imports
**`request_firmware` and `release_firmware`**, verified with `nm -u`.

No module was installed or loaded, no firmware was loaded, and no GPU was
opened, passed through or probed. Both modules passed compilation and final
modpost/link; their vermagic matches the patched kernel release
`6.18.57-dirty SMP`. The GPU configuration itself also boots the same C entry
with four workers, CPL 0, no initramfs and no user-space init. Its one control
boot reached ready in 1.268350 s wall time and exited by QMP; that single run
is not a performance comparison. See [GPU-profile boot](logs/modelos-gpu-kvm.log)
and [clean module-build result](logs/nvidia-build.log).

| Artifact | File bytes | text | data | bss |
| --- | ---: | ---: | ---: | ---: |
| GPU-profile bzImage | 1,217,536 | - | - | - |
| GPU-profile vmlinux | 11,192,472 | 4,444,546 | 1,574,148 | 864,256 |
| nvidia.ko | 21,144,000 | 14,906,020 | 211,502 | 61,424 |
| nvidia-uvm.ko | 1,540,584 | 794,379 | 14,520 | 247,464 |
| Linux-facing nv-interface.o | - | 372,533 | 143,200 | 28,304 |

The modules are separate ELF artifacts, not included in the bzImage. These
sizes exclude GSP firmware, CUDA user libraries, runtime allocations and GPU
memory, and are not measurements of loaded driver RAM.

#### Additional configuration and retained dependencies

The exact resolved delta is [gpu-config-diff.txt](inventory/gpu-config-diff.txt).
Four requested switches and one selected framework establish this build:

| Option / subsystem | Evidence and role |
| --- | --- |
| `MODULES=y` | the minimal profile fails immediately: external modules cannot be built when MODULES is off; ELF module loading is separate from the disabled user executable loader |
| `PROC_FS=y` | unmodified `nv-caps.c` fails to compile without its proc capability-directory helpers, even though other NVIDIA proc code is guarded |
| `SYNC_FILE=y` -> `DMA_SHARED_BUFFER=y` | provides the hidden DMA-BUF framework without enabling DRM; UVM modpost otherwise reports missing `dma_buf_export`, `dma_buf_dynamic_attach`, `dma_buf_get`, etc. |
| `FW_LOADER=y` | supplies the real firmware request/release mechanism; build-only success with a stub would not support GSP startup |
| scheduler/kthreads/workqueues/RCU | already retained; actual imports include `kthread_create_on_node`, `kthread_stop`, `queue_work_on`, `schedule` and synchronization helpers |
| core mm and mapping APIs | already retained; vmalloc/vmap, page allocation/pinning and mapping interfaces are used by the modules |
| PCI and DMA | already retained; imports include PCI registration/configuration/BAR helpers and `dma_map_page_attrs`, `dma_map_sg_attrs`, `dma_alloc_attrs` |
| IOMMU, MMU notifiers/HMM, sysfs and MSI | not enabled in this compile profile; this result does not qualify those hardware/memory-management paths or prove full CUDA/UVM functionality without them |

Procfs also brings its normal sysctl/page-monitor defaults, and module support
selects executable-memory machinery. These are listed in the complete delta;
the GPU profile is a measured compatibility configuration, not a claim of the
smallest possible GPU runtime. BINFMT_ELF, MULTIUSER, networking and block
storage remain disabled. Failure excerpts are in
[nvidia-dependencies.log](logs/nvidia-dependencies.log); final imports are in
[nvidia-imports.txt](inventory/nvidia-imports.txt).

The [NVIDIA release README](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/615.78.08/README.md)
requires matching GSP firmware and user driver components. The module metadata
lists versioned firmware names including `nvidia/615.78.08/gsp_tu10x.bin` and
`gsp_ga10x.bin`. No firmware assets were included: `EXTRA_FIRMWARE` is empty,
and the user-helper fallback remains off. A real no-rootfs GPU image must
provide its target's matching firmware through built-in firmware or another
explicit in-kernel storage path. Module loading, PCI/device initialization,
interrupts, DMA coherence, IOMMU/SVA and actual command execution remain
unverified because this lane deliberately has no GPU.

## K6: selected GPU integration and next steps

Operator quote 26 selects a modified built-in driver and direct RM calls.
There is no libcuda or CUDA user space. The earlier UKL/libcuda proposal is
superseded. The compile-checked transport, typed allocation/control sequence,
GPFIFO/USERD/QMD launch sketch, limitations and exact dedicated bare-metal
acceptance are in [direct-rm.md](trim/direct-rm.md). GPU operation remains
unverified without hardware; no GPU or passthrough was used in this lane.

The next hardware milestone is one GPU-written result and completion, then
ring wrap, DMA visibility, resource cleanup and bounded failure handling.
Only after that should the kernel caller be connected to real model serving.
A load-time GPU compiler, cubin resource-manifest extraction and validated
architecture-specific QMD construction are still integration work.

### Proposed design clarifications (governing design file unchanged)

- Distinguish the trim lane's C/Rust boot and driver build from the separate
  serve lane's model-execution results.
- Record that user syscall/exec/MM/VFS implementations are removed in the
  current kernel-only build. Kernel workers, physical allocation and explicit
  kernel/GPU mappings still have actual consumers.
- Describe one service mapping plus the kernel text-patching page-table root;
  vmalloc/ioremap can populate kernel mappings. This is not a per-process VMA
  abstraction or a claim that all memory is one immutable static arena.
- Keep driver compile/link, no-GPU boot, hardware probe/GSP startup, DMA,
  command execution and model serving as separate acceptance results.

## Historical reproduction and artifact boundaries

Configs and ordered Linux patches are committed under `kernel/`; the build
script checks the pinned base and patch contents using a temporary index,
preserving the source checkout's real index. Linux, NVIDIA sources, outputs
and full transient build logs stay outside the repository. `JOBS=2` was used
for the initial builds on lab; later builds used `JOBS=4`, and guests were serialized at 1 GiB/four vCPUs.
No other Pod, host or cluster configuration was modified.

```sh
# Debian 13 prerequisites in the development container
apt-get install make gcc git flex bison bc libelf-dev libssl-dev \
    clang lld llvm rustc rust-src bindgen python3 qemu-system-x86 \
    cpio gzip busybox-static

kernel/build.sh baseline
kernel/make-initramfs.sh
kernel/boot.sh baseline
kernel/build.sh tiny
kernel/boot.sh tiny
kernel/build.sh modelos
kernel/boot.sh modelos
kernel/build.sh modelos-rust
kernel/boot.sh modelos-rust
python3 kernel/inventory.py modelos
kernel/build.sh modelos-gpu
JOBS=2 kernel/nvidia-build.sh modelos-gpu
```

Use `ACCEL=tcg kernel/boot.sh <profile>` for functional fallback if KVM is
unavailable, retaining its exact error; do not compare those times with KVM.
Record any future config/compiler/firmware changes as new measurements rather
than reusing the results above.

## Source-elimination continuation

The inventory classification and reference evidence are in
[trim/classification.md](trim/classification.md) and
[trim/before-reference-edges.tsv](trim/before-reference-edges.tsv). Quote 26
supersedes quote 25's tripwire plan and unchanged-driver constraint. The trim
lane preserves the separate serving lane's paths and Linux tree.

### Quote 26: deletion replaces the tripwire plan

The operator superseded T3: no tripwire, no panic fence, no libcuda, and the
NVIDIA driver may be modified. The uncommitted tripwire patch was reversed
and removed. No ten-minute transition-count test is claimed. The tests below
exercise actual kernel workers, while the source/link audit establishes which
user entry paths are absent. The original K5 compatibility profile above is
historical evidence, not a requirement to preserve unmodified drivers.

Removal 1 (`modelos-cut-entry`): source-exclude native syscall dispatch/table,
SYSCALL/SYSRET assembly, the IRET user-return trampoline, user NMI and IST-debug
stack-switch branches, generic enter/exit-to-user work, and ptrace request
handlers. Omit user code/data descriptors from the GDT, clear EFER.SCE and
SYSCALL target MSRs, disable IA32/x32/FRED/Xen and legacy vsyscall. Kernel IRET
for IRQ/NMI and the GS-load exception fixup remain hardware plumbing. PID 1 is
created by `kernel_thread`, and a returning worker calls `do_exit`, with no
exec-to-user escape. `SYSCALL_DEFINE` bodies are source-excluded in the generic
kernel/mm/fs/ipc and x86 code; this is preprocessing deletion, not replacement
panic routines. Remaining user-mm/VFS consumers are the next removal.

KVM, 1 GiB, four CPUs, no initrd/disk/network: all four bound workers did busy
arithmetic for 20 seconds, reporting CPL 0 and `mm=none`; QMP quit cleanly.
`bzImage` = 1,000,448 bytes, `vmlinux` = 10,411,976 bytes, text/data/bss =
3,935,281 / 1,484,804 / 851,968 bytes. One residual syscall wrapper
(`__x64_sys_getrandom`, outside those directories), `kernel_execve`, and user-mm
helpers remain at this step; this is **not** yet complete user-support removal.
The separate `modelos-cut-entry-nvidia` ABI profile still enables MODULES and
PROC_FS to compile the unchanged driver as a diagnostic: nvidia and UVM both
passed final modpost/link. Its exports intentionally differ from the CPU image.
The next driver revision removes that compatibility constraint.

Evidence: [boot](trim/entry-boot.log), [ELF and source metrics](trim/entry-measure.json),
[object inventory](trim/entry-inventory.tsv), [driver build](trim/entry-nvidia-build.log).
`kernel/measure.py --preprocess` counts active main-source line positions, not
headers or live semantic LOC; full selected input lines and final symbol lists
are also retained. Discarded functions can still occur in the input count.

### Removal 2: CPU user memory and VFS are absent

`0004-remove-exec-and-user-mm-roots.patch` source-excludes the remaining user
helpers and removes the complete VFS, user VMA/mmap/brk/COW/rmap/GUP, swap,
file/page-cache/writeback and user reclaim units from Kbuild. No process
address space is cloned or destroyed, no filesystem/file table is inherited,
and no signal is delivered to user space. Internal kernel task allocation,
IDs, stack switching, driver workqueues and physical allocation remain.
The modified-driver built-in qualification is recorded in the following work;
this checkpoint establishes the CPU image and does not claim GPU execution.

Four workers passed a 30-second KVM run (all four reached their 20-second busy
report), CPL 0, `mm=none`, no initrd, no disk/network export. QMP quit cleanly.
Boot wall time was 0.585247 s for this run, not a performance guarantee.
The final ELF audit found zero symbols in all measured syscall/exec/user-mm,
user-signal/ptrace, user-return, VFS and module-loader families. It is a
specified-family audit; unused user-copy helpers are investigated separately.

| Measurement | Removal 2 |
| --- | ---: |
| bzImage bytes | 873472 |
| Complete vmlinux ELF bytes | 11236168 |
| ELF text / data / bss bytes | 3765277 / 1443928 / 798720 |
| Defined sized symbols / text symbols | 14024 / 10133 |
| Selected compilation input files / full input lines | 662 / 479247 |
| Active main-source line positions | 214344 |

The compiler is now Clang 19 ThinLTO with section GC; the earlier C baseline
used GCC. Byte changes therefore include compiler/linker effects. Complete ELF
size can grow while bzImage/loadable sections shrink; symbols, relocations and
alignment are not resident executable work. Input-line counts include inactive
source text; active counts exclude headers and C files included by other C
files, and include functions later discarded by the linker. Neither is claimed
as live semantic LOC. The metric file retains its exact definition and hashes.

A real mixed consumer was `poking_init -> mm_alloc`: x86 text patching needs a
separate kernel-only page-table root. The patch replaces the general allocator
with `modelos_kernel_mm_alloc`, initializing only the kernel page-table context.
It has no user VMA tree, executable file, COW, rmap or per-process owner, and is
never assigned to task->mm. The obsolete mm_struct user-copy slab is omitted.
This is a proposed clarification to design.md's 'one static mapping' wording:
there is one service mapping plus this kernel text-patching root; kernel
vmap/ioremap can also populate mappings. No design/instruction file was edited.

Two failed attempts were useful checks: overriding `LDFLAGS_vmlinux` for extra
link diagnostics removed x86's 2 MiB LOAD alignment (fixed by the normal build
script), and an overbroad pidfd exclusion also removed task allocation (fixed
by narrowing it to pidfd setup). The final boot log is from the corrected image.
No tripwire or transition-count result is used.

Evidence: [boot](trim/mm-boot.log), [ELF/source metrics](trim/mm-measure.json),
[current classification](trim/classification.md),
[selected function exclusions](trim/source-exclusions.tsv).

## Quote 26: modified built-in driver, direct RM transport

This section supersedes the earlier unchanged-module and libcuda/UKL GPU
options. The selected direction has **no libcuda or CUDA user space**; the
driver may be changed. No tripwire is included. CPU user execution paths are
removed from the kernel-only build rather than replaced with panic stubs.

After removal 2, the Rust entry also boots without init/initramfs: bzImage
930,816 bytes, vmlinux 11,725,584 bytes; one wall-to-ready sample 0.580786 s.
Four workers remain busy through the 20-second messages, all CPL 0/mm=none.
See [Rust log](trim/mm-rust-boot.log).

Removal 3 builds modified NVIDIA 615.78.08 **into vmlinux**, with MODULES,
PROC_FS, SYSFS and TTY disabled and the fs archive empty. Its character-device,
file operation, ioctl, user mmap/pinning and procfs caps implementations are
removed. NVLink/NVSwitch kernel memory/DMA/time support remains where the
portable core calls it; their user frontends do not. UVM is omitted because
this path uses an RM-owned GPU VA space. It does not preserve a working user
UVM API. The CPU microcode firmware loader is omitted in this profile: it was
a newly exposed consumer of the removed user iterator code. Guest CPU
microcode is supplied by the hypervisor; dedicated bare-metal testing must
provide CPU microcode before entering this kernel if necessary.

The driver and a direct-RM submission component both compile and link:
bzImage 7,857,152 bytes, vmlinux 27,282,728 bytes, one KVM wall-to-ready sample
0.762565 s. The log says `MODELOS_NVIDIA: built-in RM, no GPU in this VM` and
`MODELOS_SUBMISSION_SKETCH ... hardware validation pending`, followed by four
busy CPL-0/mm-none workers. See [build](trim/builtin-gpu-build.log),
[boot](trim/builtin-gpu-boot.log) and [direct RM design/acceptance](trim/direct-rm.md).
The final link retains all five `modelos_rm_*` bridge methods; these are
actual references to the kernel RM API, not ioctl forwarding.

This is compile/link and no-GPU boot acceptance. It does **not** establish
working GPU initialization or execution. The submission sketch requires an
architecture-validated QMD and load-time code/resource manifest. An actual
load-time compiler and model GPU serving remain future work. No GPU, device
passthrough or host changes were used.

## Removal 4: remove residual user-copy/frame/group paths

Patch 0006 removes `start_thread`, `user_mode_thread`, user-memory copy/get/put
objects and string/FIFO/bitmap helpers, siginfo/syslog/time-value copying and
nanosleep restart/copyout. It removes user TID writes from both cloning and
`schedule_tail`, plus process-group signal and parent-notification helpers.
Kernel nofault probing remains through inline exception-table accesses;
`copy_from_kernel_nofault` is not a user address-space operation.

IBT was disabled in these profiles: its KEEP'd sealing metadata rooted unused
functions. Other x86 metadata (alternatives, exception tables and SMP lock
sites) also constrains ordinary section GC, so explicit source exclusions were
still necessary. This is an experimental size profile with changed mitigation
settings, not a claim of equivalent hardening to defconfig.

The added kernel-thread lifecycle check found a real regression in removal 2:
`mm_release` had also completed the wait used by `kthread_stop`. The failed
[log](trim/lifecycle-before-fix.log) stops at that wait. The corrected path
extracts completion under task_lock without user MM, futex or TID writes.
C, Rust and built-in NVIDIA boots now return 37 from a real stopped kernel
thread, then run four busy workers. The no-reclaim allocator preserves the
`__GFP_NOFAIL` wait/retry contract; ordinary exhausted allocations fail. With
no reclaim/OOM policy, no-fail callers can wait indefinitely under pressure;
these bounded boots are not a memory-pressure qualification.

Static final-ELF audits find default user GDT entries 4/5/6 zero, no selected
user-entry/frame/exec/MM symbols, and no SYSCALL/SYSENTER/SYSRET/SYSEXIT
instructions. Kernel IRET remains for IRQ/NMI return. This is source/ELF
structural evidence, not a transition counter. No tripwire or panic stub was
added. The kernel-only entry paths removed are listed in the classification.

| Profile | bzImage bytes | vmlinux bytes | Sized symbols | Active main-source lines |
| --- | ---: | ---: | ---: | ---: |
| modelos-trim-final | 742400 | 11108088 | 11152 | 208605 |
| modelos-trim-final-gpu | 7431168 | 24957800 | 33445 | 225699 |
| modelos-trim-final-rust | 746496 | 11119376 | 11332 | 211424 |

[Per-directory input accounting](trim/final-gpu-groups.json) separates Linux
ThinLTO input object bytes from native NVIDIA core inputs. These are pre-link
file sizes, not resident code sizes. The core's full selected/generated source
lines are counted separately; Linux active-line counts exclude headers and
included C files. [bloat-o-meter](trim/mm-to-final-bloat.txt) compares the prior
Clang C image to this C image. All raw metrics contain image/config hashes and
state the counting method. The explicit symbol families, including newly added
user-copy and frame/group checks, are empty in all three images.

The [driver import list](trim/driver-linux-imports.tsv) records undefined
references from NVIDIA core/interface inputs and whether each target survives
in the final ELF. Not every pre-link reference remains after GC. Literal
source call sites accompany it; neither is treated as proof of GPU operation.

## Removal 5: user identity allocation, queues, quotas and groups

Patch 0007 removes UID/credential caches and allocation, per-user process and
signal quotas, dynamic user namespace registration, PGID/SID attachment and
detachment, user stack unwinding, user vmalloc/memdup APIs and their boot
caches. It removes queued POSIX signal allocation/delivery as a whole;
minimal empty pending-state cleanup and kernel task notification flags remain.
Task locks, signal_struct lifetime counters and kthread_stop completion are
kernel lifecycle consumers. Fixed root identity/namespace records remain for
kernel API/layout readers; credentials are shared immutable records with no
prepare/commit/change-user API or user cache. This does not claim that every
legacy field has been erased from Linux's task/credential structure layouts.

The usermode-helper object is omitted entirely, including prior error-return
stubs. Kernel shutdown/reboot calls its kernel implementation directly, with
no command strings, argv, helper-disable operation or attempted user program.
Firmware lookup is built-in-only: after built-in lookup misses it returns
ENOENT, with no filesystem credentials or user/sysfs fallback. Exception
handling retains kernel fixup/die semantics and deletes its user signal tail;
there is no replacement user-entry panic path. User-mm speculation/return
callbacks are omitted; hardware kernel/TLB mechanisms remain.

| Profile | bzImage bytes | vmlinux bytes | Sized symbols | Active main-source lines |
| --- | ---: | ---: | ---: | ---: |
| modelos-trim-core | 738304 | 11103656 | 11058 | 205845 |
| modelos-trim-core-rust | 738304 | 11114888 | 11238 | 208664 |
| modelos-trim-core-gpu | 7422976 | 24953320 | 33351 | 222919 |

All three images passed the real stop/return test (37), four busy workers
through 20 seconds, CPL 0/mm=none, and clean QMP quit in a 30-second KVM run.
[Entry audits](trim/core-entry.json), [driver entry audit](trim/core-gpu-entry.json),
[Rust audit](trim/core-rust-entry.json), raw logs/metrics and
[bloat delta](trim/final-to-core-bloat.txt) accompany the configs.
All expanded user-identity/queue/helper symbol families are empty.

## Final configuration reduction and adapter ownership

The CPU-only image has no PCI or Virtio devices to consume those buses.
Turning PCI off and removing Virtio therefore reduces its bzImage from
738,304 to 644,096 bytes, while all four CPUs still boot through ACPI/APIC.
The NVIDIA profile retains PCI/MSI for its real driver consumer and removes
Virtio. ACPI remains for CPU/table discovery in this boot configuration;
replacing it with a platform-specific topology parser is a separate hardware
port, not a reason to keep user execution support.

The submission component now uses `nvidia_get_gpuid_list` and
`nvidia_dev_get` before its RM calls. This is the existing kernel analogue of
device open, including `nv_open_device -> rm_init_adapter`, GSP, IRQ and
worker setup plus reset-aware reference accounting. GPU ID is translated with
GET_ID_INFO_V2 instead of being confused with deviceInstance. Recursive RM
free is checked, and only success releases the adapter and stack. No initcall
invokes those operations in this no-GPU VM.

Current symbol families are all empty, including user identity/queue/helpers,
user copies, frames/groups, syscall/exec/MM, signal/ptrace/return, VFS,
module loading and NVIDIA character frontends. A family audit is explicitly
bounded by its patterns; the entry source deletion and descriptor/opcode
audit provide the structural execution argument. The compiler-selected main
source counts are:

| Profile | Selected input files | Full main-source lines | Active main-source positions |
| --- | ---: | ---: | ---: |
| modelos-trim-cpu | 595 | 426579 | 181323 |
| modelos-trim-cpu-rust | 605 | 429485 | 184142 |
| modelos-trim-nvidia-gpu | 687 | 500992 | 218015 |

The native NVIDIA core additionally compiles 1,101 selected/generated source
files with 854,671 full input lines and 29,957,704 bytes of native input
objects before partial/final GC. These are input accounting figures, not live
code size. Linux ThinLTO object sizes and per-directory full input counts are
in the group inventories. Active counts exclude headers and C-included C
files, include later-discarded functions, and count Rust as full source.
[Final bus-reduction bloat delta](trim/core-to-current-bloat.txt) compares two
Clang C images. All JSON measurements retain ELF/config hashes.

What remains has a kernel/hardware caller: kernel tasks/IDs and stack/context
switching for workers/driver queues; RCU/locks/timers/IRQs; physical pages/slab
and kernel page tables; kernel vmap/ioremap for RM buffers and BARs; PCI/DMA/MSI
in the GPU profile; built-in firmware lookup for GSP; and serial printk.
`poking_init` retains its separate kernel text-patching page-table root.
Fixed task/credential/namespace structure fields are compatibility data, not
user-process, identity-allocation or VMA services. See the classification and
literal driver call sites for each retained inventory group.

The next acceptance boundary is dedicated hardware: matching built-in GSP,
adapter initialization, one real GPU-written output and completion, ring wrap,
DMA visibility and checked drain/free/error recovery. The detailed procedure
is in direct-rm.md. Only then connect the serving workload and specialize the
RM class/HAL set from an observed hardware initialization/submission trace.
Kernel scheduler/vmap services can later be replaced by ModelOS executors and
arenas at their documented driver call sites; the current build still has
those actual consumers. No hardware-execution or model-serving result is
inferred from this compile/link experiment.

The published snapshot was rebuilt through the migrated pin-based helpers and
passed a 30-second, four-vCPU KVM run without GPU/initramfs/user init. All four
workers reached the 20-second busy report at CPL 0/mm=none; kthread exit
returned 37. See [publication build](forks/publication-build.log) and
[publication boot](forks/publication-boot.log). GitHub ref API checks matched
both branch heads listed above. This establishes publication/rebuild/no-GPU
boot, not GPU execution.

Final shared-worktree synchronization attempted `git pull --rebase`, which Git
refused because another lane had uncommitted test-result updates. Those files
and index entries were left in place. `git fetch` plus `git merge --ff-only`
synchronized main without stashing or rewriting history; only trim-owned paths
were staged for this continuation commit. Publication used a normal push.
