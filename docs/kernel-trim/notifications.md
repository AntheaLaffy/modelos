# Removing kobject and thermal userspace interface roots

The public Linux rebuild pin is [`93cac5643adfe623614d82bc511ed888fc7013ff`](https://github.com/yunwei37/linux/commit/93cac5643adfe623614d82bc511ed888fc7013ff),
branch `modelos/v6.18.57`. The tested NVIDIA pin remains
`194190ef8111df5b95eee594b8750afa2646b03f`; later driver branch advances are
recorded separately, not silently qualified. The source manifest exports
**26 core commits / 27 with receive-only KHO**, both applied independently to
v6.18.57. [Series proof](notifications/series-application.json),
[publication/source proof](notifications/publication.json), [apply/rebase recipe](serving-rebase.md).
Production implementation is maintained only in the fork.

## Decisions supported by actual references

- [dispatch `63029bf8c6dd`](https://github.com/yunwei37/linux/commit/63029bf8c6dd6c99d9b77dd64fbb28208cee0ff7).
- [producers `478107189bb2`](https://github.com/yunwei37/linux/commit/478107189bb22b0dced372cc7d8a553bc0ee676b).
- [thermal `78fafa40b4a5`](https://github.com/yunwei37/linux/commit/78fafa40b4a51d59a19da152ad7712aa66ee459a).

1. **Generic kobject dispatch.** `kobj_attr_show/store` are retained by the
   two function pointers in `kobj_sysfs_ops`. That table is retained by the
   dynamic-kobject, kset, class-directory, software-node and ACPI-hotplug ktypes
   in the measured serving ELF. [Exact pointer bytes and holders](notifications/before-pointers.json).
   The five source files contain six initializer roots, including the
   configuration-dependent IRQ sysfs type. The functions, table/export and
   reference-profile initializer fields are source-excluded together.
   Release/refcount, hierarchy, namespace and ownership operations remain.
   [Source initializer map](notifications/dispatch-roots.json).
2. **Uevent production.** `lib/kobject_uevent.o` is omitted, including its
   environment allocation, formatter, sequence counter, Netlink socket/initcall
   and multicast path. Selected standalone emission/suppression calls, pure
   ACPI event helpers and PCI recovery notifications are excluded. The device
   and bus event tables and selected bus/class callbacks are also excluded;
   their existing kset creation calls receive NULL optional event ops. No event
   no-op shim is added. Rename/move keep their real name/parent/refcount work,
   while old-path/environment allocations solely for events are excluded.
   Automatic binding, bus/power notifiers and actual PCI recovery remain.
   [Direct call references](notifications/before-callers.json),
   [callback roots](notifications/callback-roots.json),
   [per-file source decisions](notifications/producer-decisions.json).
3. **Thermal user interfaces.** `thermal_sysfs.o` and `thermal_thresholds.o`
   are omitted. Zone/cooling sysfs setup/teardown, binding attributes and their
   callbacks, policy-list formatting and user-threshold lifecycle calls are
   excluded. Only the disabled Thermal Netlink commands populate that threshold
   list; it stays empty in the reference image. Removing its adjustment leaves
   the preceding hardware-trip calculation intact. The configured step-wise
   governor, cooling state changes, polling, trip programming and real ACPI
   critical action remain. [Consumer/options proof](notifications/consumer-decisions.json).
   This requires the shipped SYSFS/THERMAL_NETLINK/STATISTICS/HWMON/DEBUGFS-off
   reference configuration. Other consumers/configurations need an explicit port.

There is no new production option, panic fence or compatibility stub. Ordinary
Linux retains the original branches. Source grep includes inactive branches;
the final ELF call/data references identify the actually retained roots. The
series is an x86-64 kernel-only specialization, not a general Linux ABI.

## Measurements

| Profile | bzImage before → after (bytes) | ELF before → after (bytes) | Sized symbols before → after |
| --- | ---: | ---: | ---: |
| modelos-trim-cpu | 623616 → 623616 | 10986544 → 10985144 | 8836 → 8807 |
| modelos-trim-cpu-rust | 623616 → 623616 | 10987888 → 10986496 | 8845 → 8816 |
| modelos-serve-rebase-probe | 939008 → 934912 | 10277352 → 10272872 | 14112 → 14007 |
| modelos-trim-nvidia-gpu | 7398400 → 7394304 | 24930472 → 24929040 | 32860 → 32830 |
| modelos-kho-receiver | 627712 → 623616 | 10988816 → 10987416 | 8882 → 8853 |
| modelos-kho-nvidia | 7398400 → 7398400 | 24932800 → 24931376 | 32905 → 32875 |

| Cut | CPU-service bzImage delta | Sized-symbol delta | Active main-source-position delta |
| --- | ---: | ---: | ---: |
| dispatch | 0 | -3 | -30 |
| producers | 0 | -37 | -591 |
| thermal | -4096 | -65 | -626 |

- modelos-trim-cpu: 179654 → 178605 active main-source positions.
- modelos-serve-rebase-probe: 301453 → 300206 active main-source positions.

[One three-stage summary](notifications/summary.json) contains all six profiles,
config/ELF hashes, sections, selected inputs and changed main-source positions.
[Archive input groups](notifications/inventory.json) keep Linux and NVIDIA core
accounting separate. Pre-link object bytes include LLVM IR/metadata and are not
resident code size. Full main-source lines include inactive branches; active
positions exclude headers and precede final-link GC. ELF totals include symbol
metadata; text/data/bss columns are also supplied. Compression alignment can hide
changes in source, sections and ELF size.

Final minimal incoming KHO cost against the matching image:

- modelos-trim-cpu: 0 compressed bytes, 2272 ELF bytes, 46 sized symbols.
- modelos-trim-nvidia-gpu: 4096 compressed bytes, 2336 ELF bytes, 45 sized symbols.

The CPU compressed delta is now zero while its ELF/symbol cost remains positive;
that is compression granularity, not free restore code. No page migration,
user rmap, page LRU, swap, CMA or producer loader is restored. Each warm test
preserves the exact 2-MiB region at `0x13ba00000`, FNV32 `6f9c9dc5`.
[KHO implementation and earlier failure closure](kho/README.md).

## Functional acceptance and matched thermal control

After each cut all six profiles build; five cold KVM guests reach four busy
workers at CPL0/`mm=none` for 20 seconds, including Rust entry and kthread
stop/return37. Static audits find zero default CPU-user GDT descriptors, no
historical user-entry symbols and no syscall/sysret/sysenter/sysexit instructions.
Kernel IRET remains for IRQ/NMI return; this is not a runtime tripwire or counter.
The actual CPU Qwen3-0.6B client passes five 64-token reference arrays (320/320),
concurrency/cancellation, 100 lifetime requests and budget-zero rejection. Final
counters are 115 admitted/115 released and zero active/live/arena/user tasks.
Warm KHO and built-in RM links pass; the RM no-GPU fixture explicitly skips
hardware execution. Stage receipts: [dispatch](notifications/dispatch/validation.json),
[producers](notifications/producers/validation.json),
[thermal](notifications/thermal/validation.json). Normal-Linux object controls
verify the original interfaces remain defined; these are not full standalone
normal-Linux hardware qualifications. [Controls](notifications/normal-controls.json).

A separate, bounded CPU probe invokes the **real thermal core** with a fake
sensor/cooling device. Before and after the thermal cut, identical fixture and
config hashes produce cooling `0 → 1 → 0`, critical callback count1, four trip
programming calls and exact `38999/90000` hardware-window arguments. Both
source overlays are restored and canonical CPU artifacts stay unchanged.
[Before control](notifications/thermal-probe-control.json),
[after result](notifications/thermal-probe.json), [console](notifications/thermal-probe.log).
The same fixture also passes on the clean published pin, with an empty source diff
and unchanged canonical artifacts. [Public result](notifications/thermal-probe-public.json),
[console](notifications/thermal-probe-public.log).
The synthetic critical callback counts dispatch; physical emergency poweroff and
real sensor hardware are not exercised. The probe is not in the shipped kernel.

Reproduce from the pinned fork after building the canonical C profile:

```sh
python3 kernel/test-thermal.py --profile modelos-thermal-check \
  --log-dir /workspaces/logs/modelos-thermal-check
```

The output profile must be new. The script copies the reference build cache,
adds one explicit temporary built-in fixture, runs a 1-GiB/four-vCPU KVM guest,
quits its own VM and restores the source. It never adds a persistent config flag.
The initial probe incorrectly expected39000; upstream `thermal_zone_handle_trips`
programs `td->threshold - 1` to avoid immediate repeated interrupts. The strict
expectation was corrected to38999 after reading that code, then both the uncut
control and cut image passed. No production behavior was changed to satisfy it.

## Provenance, limits and remaining work

The common fresh baseline is `d6deb5692e3e`, including the serving owner's
session/buddy work. It passes actual CPU service and warm KHO before these cuts.
Two later concurrent receiver additions were retained. Their DPS/REQUEST/TCP
options stay off in all six profiles; [per-parent inactive-source proof](notifications/inactive-upstream.json)
separates that work from the measured cuts. Application file hashes match the
public pin. Public C is rebuilt/booted again; its hash identity and build stamps
are recorded explicitly. Equal sizes/counts do not imply byte identity or a clean
reproducible build. [Public receipt](notifications/publication.json).
Depth64 covers this exact pin, with minimum depth52 across exported commits and
parents. [Ancestry proof](notifications/shallow-ancestry.json).

A shared-PVC ENOSPC interrupted a generated-header step. Only this lane's retired
intermediate caches were reclaimed; historical images/configs/System.map hashes
were preserved. The partial generated header was regenerated and the complete
final-source checks rerun. [Reclaim receipt](notifications/retired-cache-reclaim.json).
No other lane's files, host, node, cluster or GPU was changed.

The four historical serving symbols `do_mmap`, `handle_mm_fault`, `start_thread`
and `user_mode_thread` remain absent; their original incoming-reference map and
source exclusions are in [the serving recipe](serving-rebase.md#what-retained-the-four-historical-serving-symbols).
This is not complete frontend closure. Outgoing route Netlink and residual
ACPI/PCI/PnP/cache attribute metadata still retain code. They are next source-root
candidates, not evidence of a userspace reader or a hardware requirement.
[Remaining symbol candidates and real lifecycle consumers](notifications/remaining-controls.json).
Names alone do not classify a helper: AML stores, xarray/maple writes, TCP state
changes and printk/SysRq diagnostic helpers are real kernel consumers, not sysfs
merely because their names end in `show/store`.

No GPU hardware was accessed. Dedicated `modelos.nv_test=1` store/wrap/cleanup
acceptance is still pending in the shared reports; L1/DPS hardware execution and
the CPU fixture SKIP do not establish it. The serve owner should use an RM-enabled
image from the pinned kernel/driver, append `modelos.nv_test=1 modelos.nv_gpu=0`
to its own GPU guest command line and retain image/config hashes and this exact
result (a retained DPS-only executor is not the dedicated RM test):

```text
MODELOS_NVTEST PASS launches=1025 wraps=1 output=0x4d4f534b completion=1025 cleanup=ok cpl=0 mm=none
```

The FP32 CPU fixture is functional/size evidence, not Qwen DPS GPU performance,
NVFP4 or disk/expert-offload qualification. Passing normal clients also does not
close the independent incomplete/idle-connection availability finding. The serving
owner's implementation and negative recovery tests remain separate.

Before committing ModelOS, the required pull/rebase was blocked by another
lane’s dirty reports. Fetch plus fast-forward-only merge confirmed main was
current; only owned trim paths are committed. [Sync receipt](notifications/main-sync.json).
