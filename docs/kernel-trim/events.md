# Event input and Netlink control removal

Rebuild Linux [`4c53bcc1dbfc8f116e5aa8575247dc9e5b8ebac9`](https://github.com/yunwei37/linux/commit/4c53bcc1dbfc8f116e5aa8575247dc9e5b8ebac9)
with NVIDIA `194190ef8111df5b95eee594b8750afa2646b03f`.
Source commits `5c3f6d8659aed34c694b266a93724f42cdb55e0d` and
`99201c68e96fa6e3da7cc63fc3f785a05ab9c628` extend the canonical manifest to
**15 core patches / 16 with KHO**. Both exports apply cleanly to v6.18.57
in isolated indexes. The old fourth patch retains its two whitespace warnings.
[Patch hashes and result trees](events/series-application.json).

## Consumers and cuts

The baseline is `eb321a695`. These classification-(a) inputs have no consumer
in the kernel-only image. References come from baseline serving-ELF calls and
pointer bytes, together with the named source registrations.

| Input | Retaining edge | Source cut |
| --- | --- | --- |
| Synthetic uevent text/UUID | `driver_attr_uevent.store` -> `uevent_store` -> `kobject_synth_uevent`; bus attribute/store -> same parser | Exclude device/driver/bus attributes, registration/removal/ownership steps and parser bodies/declaration |
| Uevent Netlink input | `uevent_net_init` assigns `uevent_net_rcv` to `netlink_kernel_cfg.input` | Exclude receive/forward bodies and input assignment |
| Netlink socket addresses | `netlink_ops` offsets 24/32/56 point to bind/connect/getname | Exclude those bodies/operations plus autobind, group allocation, undo-bind and unused ioctl body |
| Public AF_NETLINK creation | `netlink_proto_init` registers `netlink_family_ops.create = netlink_create` and usersock listeners | Exclude registration, callback/table and usersock reservation |
| Thermal user management | `thermal_init` -> `thermal_netlink_init` -> `thermal_genl_family` -> operation table/doit/dumpit | Disable existing `THERMAL_NETLINK` in kernel-only mode, including all three Intel reverse selectors |

[Incoming calls](events/before-consumers.json),
[resolved attribute/protocol/family pointers](events/attribute-and-ops-references.json).
These source branches are preprocessed out under `CONFIG_MODELOS_KERNEL_ONLY`.
No panic, tripwire, replacement-success stub, new config option or new test
implementation is added. Ordinary Linux retains its interfaces.
The two source commits add 55 and remove 7 physical source lines, mostly guards;
configured compilation input decreases below.

The retained internal path is `__netlink_kernel_create` -> `sock_create_lite` ->
`__netlink_create` / `netlink_insert(sk, 0)`. `sock_create_lite` does not look up
the public family table. Selected sources have no other public AF_NETLINK
creation consumer. TCP keeps its INET bind/listen/accept/send path.
`netlink_insert` can lose its standalone symbol through inlining; its operation
still exists.

The serving config retains `THERMAL=y`, `THERMAL_GOV_STEP_WISE=y` and
`X86_PKG_TEMP_THERMAL=y`. Its ELF retains `thermal_zone_device_update`,
`__thermal_zone_device_update`, `thermal_gov_step_wise`, `step_wise_manage`,
`pkg_temp_thermal_init` and `sys_get_curr_temp`.
This validates compilation/VM behavior, not a physical sensor.
[Retained symbols](events/remaining-controls.json).

## Measurements

| Profile | bzImage bytes | Full ELF bytes | Sized symbols |
| --- | ---: | ---: | ---: |
| CPU C | 623616 | 10987152 | 8849 |
| CPU Rust | 623616 | 10988496 | 8858 |
| CPU Qwen TCP | 984064 | 10310152 | 14876 |
| RM, no firmware/GPU | 7398400 | 24931088 | 32873 |
| CPU KHO receiver | 627712 | 10989440 | 8895 |
| RM KHO, no firmware/GPU | 7402496 | 24933448 | 32918 |

Across both cuts, serving bzImage changes **965 -> 961 KiB**, full ELF
**10314808 -> 10310152 bytes**, and sized symbols **14978 -> 14876**.
Bloat-o-meter reports 2603 sized bytes removed in step one and 8129 in step two.
Full ELF and compressed sizes include different metadata, alignment and
compression effects. These figures cannot be added together.
[Per-step sizes/hashes/sections/source accounting](events/summary.json),
[input bloat](events/input/bloat.txt), [control bloat](events/control/bloat.txt).

C remains **609 KiB / 8849 sized symbols**. Step one removes 124 sized bytes
from bus registration/unregistration without changing compressed size.
C active main-source positions change **180124 -> 179911**; serving
**313397 -> 312166**, with zero preprocessing errors. This counts nonblank
selected main C/asm positions, excludes headers, and includes code later
discarded by the linker. It is compilation input, not resident LOC.
No throughput/latency improvement is claimed. The whole fork also includes
the previously credited architecture metadata-GC work; source-only exports
do not promise these exact whole-fork binary sizes.

KHO costs **4096 compressed bytes** in both CPU and RM profiles at this pin,
**2288 / 2360 full-ELF bytes**, and **46 / 45 sized symbols**. This includes
receiver relocation support. No migration/rmap/LRU/CMA or user loader is
restored. The older RM +0 compressed measurement remains valid for its
artifact; compression/packing makes it unsuitable for exact byte attribution.

## Validation after each cut

All six configurations build at `-j4`. Five cold guests (C/Rust/RM/CPU-KHO/
RM-KHO) each run four busy CPUs for at least 20 guest seconds at CPL 0,
`mm=none`, exercise kernel-thread return 37, and exit through QMP.
Entry audits find no user-entry symbols or syscall-return instructions.
`do_mmap`, `handle_mm_fault`, `start_thread` and `user_mode_thread` remain absent.

The actual CPU Qwen TCP service matches **320/320 tokens**, passes four streams
plus cancellation, 100 additional requests and zero-budget rejection,
finishes **115/115 admitted/released**, zero live/arena bytes/user tasks, and
exits client/QMP/QEMU zero. Both warm handovers restore the exact 2-MiB region
at `0x13ba00000`, `kho_boot=0 -> 1`, FNV32 `6f9c9dc5`, with four busy CPUs.
Warm receivers include the small verification probe. Built-in RM compiles;
its fixture parser passes then reports **SKIP no selected GPU**.
[Input checks/logs](events/input/), [control checks/logs](events/control/).

Cold guests use 1 GiB/4 vCPUs; service/warm handover use 4 GiB/4 vCPUs.
Cold ModelOS has no initramfs/disks/GPU. Preparation userspace in the warm
producer ends at the switch to the receiver. Tests reuse the existing bounded,
loopback-only CPU service runner. All owned guests have exited.

Normal objects retain the original event, Netlink and thermal handlers and
its config hash is unchanged. The warm test reuses the existing producer
image; it is not a new whole-producer build. [Normal controls](events/normal-controls.json).
The published snapshot passes an incremental C build check and another KVM
boot, with final ELF SHA-256 equal to the tested candidate.
[Publication/provenance](events/publication.json),
[public C measurement](events/public-cpu.json), [console](events/public-cpu-boot.log).

## Remaining consumers and owner handoff

Use the [updated serving apply/rebase recipe](serving-rebase.md), including
olddefconfig. Do not reapply the old trim prefix or overwrite the serve entry.
The test lane independently rebuilt the earlier 13-patch export, checked the
four symbols absent and passed real requests:
[frozen run](../../results/archive/docs/test-results/2026-11-01-230810Z-1933980).
That corroborates the earlier series, not a separate rebuild of the new 15.

Selected classification-(a) code still linked, with sizes in
[remaining-controls.json](events/remaining-controls.json):

- `rtnl_newlink/setlink/dellink/getlink` and `rtnetlink_rcv_msg` remain through
  registered message tables and the receive callback in `rtnetlink_init`.
- `ctrl_getfamily` remains in the generic Netlink controller operation table.
- `bind_store`, `unbind_store`, `drivers_probe_store` and
  `drivers_autoprobe_store` remain through bus/driver sysfs metadata.
  Internal device probing/binding has real consumers.

These are the next source cuts. Audited family absence does not mean that
every unused user-facing callback is gone. The earlier inventory and call-site
classification still explain retained kernel allocation/vmap, scheduler/
kthreads/workqueues, DMA/PCI/IRQ/firmware, hardware page tables, timers and SMP.

GPU L1 establishes real 5090 execution through shared built-in RM operations.
No separate 1025-launch NVTEST PASS was found in the latest checked GPU-owner
reports. The serve lane should use the [existing bounded hardware recipe](README.md#exactly-what-the-serve-lane-should-run)
at these pins, with matching firmware, and record image hashes and:

```text
MODELOS_NVTEST PASS launches=1025 wraps=1 output=0x4d4f534b completion=1025 cleanup=ok cpl=0 mm=none
```

SKIP/timeout/quarantine or changed device state fails that gate. The NVIDIA
branch independently advanced to `84953c21eafc...`; this lane keeps tested
`194190ef8111`. No GPU/owner Workspace or host/node/cluster was operated here.
