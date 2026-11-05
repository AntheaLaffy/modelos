# Controller and bus/driver sysfs source cuts

This checkpoint continues from Linux `4c53bcc1d`. The new rebuild pin is
[`f152463669f2e3d20b6bdb814b33e6f65784d218`](https://github.com/yunwei37/linux/commit/f152463669f2e3d20b6bdb814b33e6f65784d218),
branch `modelos/v6.18.57`. NVIDIA remains the tested
`194190ef8111df5b95eee594b8750afa2646b03f` snapshot. The driver source and
serve-owned implementation were not changed. [Publication/source proof](controls/publication.json).

## Two source commits and their consumers

1. [`17b6f0490f95`](https://github.com/yunwei37/linux/commit/17b6f0490f95c622579352c2aca6db96bb34c1ae)
   excludes Generic Netlink controller family/policy queries from the
   `CONFIG_MODELOS_KERNEL_ONLY` source branch: `ctrl_getfamily`,
   `ctrl_dumpfamily`, policy-dump start/iterate/done helpers, their policies,
   `genl_ctrl_ops` and the family's split-op assignments.
   In the preceding service ELF, `genl_ctrl` offset 96 points to the 120-byte
   operation table. Table offsets 8/48 point to the family get/dump callbacks;
   offsets 80/88/96 point to policy-dump start/iterate/done.
   `genl_family_find_byname` remains in source because `genl_register_family`
   uses it to reject duplicate names. Family registration, group bookkeeping
   and outgoing event construction remain; shared helpers can change inlining,
   so disappearance of an individual helper symbol is not proof of source deletion.
2. [`020c20a40304`](https://github.com/yunwei37/linux/commit/020c20a403046e32e1bbe33a42ae748d69c8393c)
   excludes bus/driver sysfs attribute dispatch, manual bind/unbind,
   drivers_probe and drivers_autoprobe callbacks and attribute objects, plus
   their registration/removal paths and now-private bus_get/bus_put helpers.
   Attribute offset 24 pointed to each store method; driver_ktype and bus_ktype
   offset 8 pointed to dispatch tables, whose offsets 0/8 pointed to show/store.
   `SYSFS=n` alone had not eliminated those cross-object roots.
   Automatic probing (`drivers_autoprobe` initialized to 1), bus/device/driver
   registration and release remain. `bus_probe_device`, `driver_attach`,
   `driver_detach` and both release callbacks remain in the final service ELF.
   The unused `device_driver_attach`/`device_driver_detach` symbols also drop
   out through GC; their shared kernel API source was not replaced with stubs.

[Actual ELF pointer references and baseline hash](controls/before-pointers.json).
These are source exclusions for the specialized build, with the ordinary Linux
branches preserved. No new config, panic, tripwire or syscall fallback was added.

## Measurements

| Profile | bzImage bytes | Full ELF bytes | Defined sized symbols |
| --- | ---: | ---: | ---: |
| CPU C | 623616 | 10986920 | 8843 |
| CPU Rust | 623616 | 10988264 | 8852 |
| CPU Qwen TCP | 984064 | 10308384 | 14834 |
| Built-in RM (no firmware/GPU) | 7398400 | 24930856 | 32867 |
| CPU KHO receiver | 627712 | 10989208 | 8889 |
| RM KHO receiver | 7398400 | 24933216 | 32912 |

The controller cut removes 20 service symbols and 300 active main-source
positions. The bus/driver cut removes 22 more service symbols and 183 more
positions. Combined service ELF changes **10310152 -> 10308384 bytes**,
symbols **14876 -> 14834**, active positions **312166 -> 311683**.
Compressed service size stays **984064 bytes (961 KiB)**.
CPU C stays **623616 bytes (609 KiB)**, loses six sized symbols and 182 active
positions (**179911 -> 179729**). The controller code was not configured in
the non-NET profiles, so the first cut did not shrink those images.

[Authoritative per-step, six-profile before/after data](controls/summary.json),
[bloat by symbol, controller](controls/controller/bloat.txt),
[bloat by symbol, sysfs](controls/sysfs/bloat.txt).
The symbol-size sums fall by 2848 and 1236 bytes in the service; these are
neither full ELF size nor compressed size. Compression and alignment can hide
small changes or shift a 4-KiB boundary. No runtime speed benefit is claimed.

Active positions are unique nonblank preprocessor line positions in selected
main C/asm files, excluding headers and including code later discarded at link.
Rust is counted as full input. CPU and service preprocessing reported zero
errors. Full selected-file lines include excluded branches; adding preprocessor
guards can increase that raw count while reducing active input.
[Per-directory archive input accounting](controls/inventory.json) reports
object-file bytes/full selected source lines, not resident subsystem bytes;
ThinLTO inputs include IR and metadata and are not added to final ELF sizes.

At this pin the receive-only KHO option costs CPU **4096 compressed / 2288 ELF
bytes / 46 sized symbols**, and RM **0 compressed / 2360 ELF bytes / 45 symbols**.
The zero compressed RM delta is a compression/layout result, not zero code.
No migration, rmap, LRU, CMA or user loader is restored. The configuration and
`ce804470d` remain the minimal incoming-only path described in the main report.

## Validation after each removal

All six profiles build with at most four jobs. Five base profiles cold-boot
under KVM, four workers report `cpl=0 mm=none` at 20 seconds, and the stop/return
probe returns 37. Rust prints its after-initcalls entry. Entry audits find
neither the four historical symbols nor the removed user-entry paths/instructions.
Built-in RM profiles still link; the no-GPU test prints fixture PASS and GPU
SKIP. That SKIP is not hardware acceptance.
[Controller cold boots](controls/controller/cold-boots.log),
[sysfs cold boots](controls/sysfs/cold-boots.log),
[validation](controls/sysfs/validation.json).

After each cut the real Qwen3-0.6B CPU TCP service passes five 64-token reference
arrays (**320/320**), four concurrent streams and a cancelled fifth prefix,
100 additional lifetime requests, zero-budget rejection, and final
**115 admitted / 115 released**, zero active/live/arena bytes and zero user tasks.
All workers progress. The bounded loopback-only four-vCPU/4-GiB VM exits through
QMP. [Controller client](controls/controller/serve-client.json),
[sysfs client](controls/sysfs/serve-client.json).

Both warm handovers preserve the exact 2-MiB region at physical
`0x13ba00000` with FNV32 `6f9c9dc5`, then run all four receiver workers.
[Controller warm log](controls/controller/warm-kho.log),
[sysfs warm log](controls/sysfs/warm-kho.log).
The physical address above 4 GiB reflects the guest PCI hole; guest RAM remains
4 GiB. No host or production service is changed.

Normal-Linux `genetlink.o` and `drivers/base/bus.o` compile and retain their
original callbacks with an unchanged producer config. This is an object-level
normal-build control, not a claim of a new whole-producer build.
[Normal controls](controls/normal-controls.json).
NVIDIA's existing compiler probe emits a nonfatal mismatch warning while
printing Clang 19.1.7 on both sides (one side also names LLD 19.1.7); incremental
image builds exit zero. It was not hidden or treated as a hardware test.
[Test orchestration corrections and preserved rejected preflight](controls/run-history.json)
distinguish failures before guest creation from the completed runtime runs.

The clean public pin is incrementally rebuilt and cold-booted again. Its ELF
hash differs from the candidate; console versions advance from #18 to #19
with a new build time. Config, size, sections and symbol counts are equal,
and both tested source patches have matching stable patch IDs in the published
commits. This proves source correspondence and a working public rebuild,
not byte reproducibility or a clean build. [Published CPU metrics](controls/public-cpu.json),
[boot excerpt](controls/public-cpu-boot.log), [provenance](controls/publication.json).

## Clean export and serving handoff

The canonical manifest exports **17 core patches / 18 with KHO**, cleanly
applied to the upstream v6.18.57 tree in isolated indexes.
[Counts, hashes and resulting trees](controls/series-application.json).
No copied implementation stack is maintained in ModelOS. Use the
[pin and apply/rebase recipe](serving-rebase.md); it preserves application
sources and lists what retained `do_mmap`, `handle_mm_fault`, `start_thread`
and `user_mode_thread` in the historical serving ELF.

The independent test lane has already accepted the preceding **15-patch**
checkpoint, including all four symbols absent and real 320-token serving.
[Independent run](../../results/archive/docs/test-results/2026-11-01-002819Z-2312034/summary.md).
That does not claim a fresh independent 17-patch runtime test; this checkpoint
has the trim-lane runtime and clean-export evidence above.

## Hardware acceptance and remaining source work

L1's real RTX 5090 replay/decoding demonstrates RM operations on hardware, but
the dedicated `modelos.nv_test=1` store/launch/wrap/cleanup test still has no
GPU-owner PASS in the shared `docs/gpu-serve/` or `serve/` records at publication.
No GPU Workspace or device was accessed by this lane.
The serve owner should run [Exactly what the serve lane should run](README.md#exactly-what-the-serve-lane-should-run)
under its existing GPU ownership/lock and record the actual kernel/driver pins.
Expected dedicated result:

```text
MODELOS_NVTEST PASS launches=1025 wraps=1 output=0x4d4f534b completion=1025 cleanup=ok cpl=0 mm=none
```

A fixture PASS, GPU SKIP or successful L1 decode cannot substitute for this line.
The handoff remains pending; do not restore user MM or introduce libcuda.

[Remaining linked controls](controls/remaining-controls.json) explicitly retain
rtnetlink command handlers and receive dispatch, generic receive dispatch and
device/class/kobject sysfs dispatch roots. `rtnetlink_net_init` still assigns
`rtnetlink_rcv` as socket input, and `rtnetlink_rtnl_msg_handlers` still maps
RTM_NEWLINK/DELLINK/GETLINK/SETLINK to their handlers; `genl_pernet_init` still
assigns `genl_rcv`. Further cuts must separate these incoming/control roots
from kernel routing, neighbour updates and driver notifications and test actual
network service again. This checkpoint does not claim complete removal of every
legacy interface, compatibility declaration or unused shared kernel API.

Hardware page tables, IRQ/APIC, timers, SMP and page allocation still have
physical execution consumers. Scheduler/kthreads/workqueues, kernel mappings,
PCI/DMA/IRQ and firmware still serve the workers/modified RM. Their existing
call-site classification remains in the main report. Size reduction is a
functional specialization result; current performance work must use a qualified
mature megakernel/framework or standard fast-kernel set on both OSs as directed
by quote 48.
