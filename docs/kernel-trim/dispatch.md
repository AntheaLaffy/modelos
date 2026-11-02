# Device/class, Generic Netlink and rtnetlink source cuts

Public rebuild pin: [`0fdc1ad915600d46ac95ccf32e3032fd7a702f59`](https://github.com/yunwei37/linux/commit/0fdc1ad915600d46ac95ccf32e3032fd7a702f59),
branch `modelos/v6.18.57`. The canonical export contains **20 core patches /
21 with KHO**. NVIDIA remains the tested `194190ef8111df5b95eee594b8750afa2646b03f`
snapshot; the separately advanced driver branch is recorded without silently
changing that pin. [Publication and patch identity](dispatch/publication.json),
[clean export/application](dispatch/series-application.json),
[rebuild/apply recipe](serving-rebase.md).

## Removed source and incoming references

* [Device/class dispatch: `1dcbc0e62af4`](https://github.com/yunwei37/linux/commit/1dcbc0e62af413efce27e2ada5473e95f48ce7de).
  Device and class kobject types each pointed at a sysfs operation table at
  offset 8; table offsets 0/8 pointed to show/store callbacks. Exclude those
  four function bodies, both tables and type assignments under
  `CONFIG_MODELOS_KERNEL_ONLY`. Release and the other type fields remain.
  [Actual baseline ELF pointers and hash](dispatch/before-pointers.json).
* [Generic receive/hooks: `9fe7bf88e01a`](https://github.com/yunwei37/linux/commit/9fe7bf88e01a04ac7c83531162c0322899b553b6).
  `genl_pernet_init` previously put `genl_rcv`, `genl_bind`, `genl_unbind` and
  `genl_release` into the kernel socket configuration. Receive dispatched
  through `netlink_rcv_skb -> genl_rcv_msg -> genl_family_rcv_msg` to command
  handlers and dump machinery. Exclude those bodies, request/dump attribute
  parsing, command lookup, operation locks and private-socket cleanup hooks.
  The notification socket is now created with a NULL configuration; no
  replacement receive function is installed. Family registration, lookup used
  by unregister, registration validation/iteration and outgoing APIs remain.
  [Before](dispatch/genl-pernet-before.asm), [after](dispatch/genl-pernet-after.asm).
* [Rtnetlink commands: `4e3a2f89e3c4`](https://github.com/yunwei37/linux/commit/4e3a2f89e3c4c589c62b73e98a907fe2f21ad040).
  Seven compiled core/IPv4 units registered message-handler tables:
  neighbour, network namespace, rtnetlink, IPv4 address, FIB, nexthop and route.
  Those tables, registration calls and seven primary receive/bind/link-command
  bodies are excluded. `rtnetlink_net_init` retains group capacity for existing
  outbound notifications but no incoming callback or user bind hook.
  [Tables and their callback names](dispatch/registration-roots.json).

Removing only the tables produced compiler-unused diagnostics for unconsumed
request handlers. Following their private call graph removed **168 static
function definitions (167 distinct names)** over seven rounds, in addition to
the seven primary entries. Their unprocessed bodies contain **7352 lines**,
including comments/blank lines and two debug/non-debug definitions of one
helper. This is not resident LOC. No warning-suppression flag, panic, tripwire,
dummy callback or additional config was introduced.
[Per-function source closure and construction recovery](dispatch/source-closure.json).

These are specialized-source exclusions; ordinary Linux keeps the original
branches. Kernel routing, neighbour/ARP maintenance and object lifetime remain
actual consumers. Normal Linux compiles all seven modified networking units,
the core/class units and genetlink with their original callbacks present and an
unchanged producer config. These are object-level controls, not a new full
producer build. [Normal controls](dispatch/normal-controls.json).

## Measurements and the concurrent application update

Three cuts on the unchanged older application:

| Step | bzImage delta | Sized-symbol delta | Active main-source-position delta |
| --- | ---: | ---: | ---: |
| attributes | 0 | -6 | -54 |
| receive | 0 | -20 | -400 |
| route | -32768 | -543 | -6528 |

At that application revision, CPU service changes **984064 -> 951296 bytes**
(**961 -> 929 KiB**), **14834 -> 14265** sized symbols and
**311683 -> 304701** active positions. CPU C remains **609 KiB**, losing six
symbols and 53 active positions. The NET-only cuts do not alter selected code
in the five non-NET profiles.
[Authoritative three-step/six-profile data](dispatch/summary.json),
[per-symbol bloat](dispatch/route/bloat.txt).

Before publication the parallel lane pushed `0c7dafd4a`, changing GPU code and
also unconditional CPU-serving timing/state fields. Its commit was preserved.
A new baseline was built with that application and without the rtnetlink cut,
then the exact tested rtnetlink patch was applied, rebuilt and runtime-tested.
On this common new application the cut still removes **32768 compressed bytes,
543 sized symbols and 6528 active positions**; canonical service active
positions are **304709**.
The new-application baseline is a build/size measurement, not a separate
baseline runtime acceptance claim.
[New-application before/after](dispatch/app-update/summary.json),
[bloat](dispatch/app-update/bloat.txt), [payload/source hashes](dispatch/app-update/source.json).

Canonical combined artifacts:

| Profile | bzImage bytes | Full ELF bytes | Defined sized symbols |
| --- | ---: | ---: | ---: |
| CPU C | 623616 | 10986688 | 8837 |
| CPU Rust | 623616 | 10988032 | 8846 |
| CPU Qwen TCP | 951296 | 10284320 | 14265 |
| Built-in RM, no firmware/GPU | 7398400 | 24930624 | 32861 |
| CPU KHO receiver | 627712 | 10988960 | 8883 |
| RM KHO receiver | 7398400 | 24932984 | 32906 |

All five other configs have NET, MODELOS_SERVE and MODELOS_L1 disabled; none
selects the seven changed NET units or the upstream changed application units.
Their already-tested ELF hashes are unchanged through that integration.
[Selected-input and artifact equivalence](dispatch/non-net-source-equivalence.json).
The clean public pin is incrementally rebuilt and cold-booted again: its C ELF
is byte-identical to the candidate, with no removed user-entry symbols.
[Public CPU metrics](dispatch/public-cpu.json), [boot](dispatch/public-cpu-boot.log).
This does not claim a clean-build reproducibility test.

Active positions count nonblank preprocessor line positions in selected main
C/asm files, excluding headers and including code later discarded by the
linker. Rust is full input. Preprocessing reports zero errors. Raw selected-file
lines include the normal Linux branches and can grow when guards are added.
[Archive/per-directory inputs](dispatch/inventory.json) include object/IR bytes
and full source lines, not resident subsystem sizes. Full ELF, symbol-size
sums and compressed size are separate quantities. No performance win is inferred.

The incoming-only KHO option now costs CPU **4096 compressed / 2272 ELF bytes /
46 sized symbols**, and RM **0 compressed / 2360 ELF bytes / 45 symbols**.
The zero RM compressed delta is alignment/compression, not zero code.
No migration/rmap/LRU/CMA or user loader was restored.

## Runtime evidence

After each cut all six profiles build with at most four jobs. Five base images
cold-boot under KVM; four workers reach 20 seconds with `cpl=0 mm=none` and the
kthread stop/return probe returns 37. Rust runs its after-initcalls entry.
Built-in RM images link and execute their no-GPU fixture, then correctly SKIP
the hardware test. These SKIPs are not GPU acceptance.
[Attribute cold boots](dispatch/attributes/cold-boots.log),
[receive cold boots](dispatch/receive/cold-boots.log),
[rtnetlink cold boots](dispatch/route/cold-boots.log).

While closing unused NET functions, the orchestration parent waited before
service execution. The final NET source was rebuilt and remeasured before its
actual runtime test. NET was off in all five cold profiles, whose hashes and
selected input units stayed unchanged. The construction helper stopped once
on two existing debug/non-debug definitions and was corrected to cover both;
no intermediate-source guest was accepted.

All three stages pass real Qwen3-0.6B TCP acceptance: five 64-token arrays
(**320/320**), four concurrent streams and a cancelled fifth prefix, 100
additional requests, zero-budget rejection and final **115/115** released
requests, zero active/live/arena bytes and zero user tasks. All workers progress.
The newer combined application passes the same full client again and exits
through QMP. Each guest uses at most four vCPUs/4 GiB; CPU service is temporary,
Pod-loopback-only, with no GPU/initrd/disks or production deployment.
[Per-stage validation](dispatch/route/validation.json),
[canonical combined client](dispatch/app-update/serve-client.json),
[run/cleanup manifest](dispatch/app-update/serve-run.json).

This is bounded normal-client acceptance. The independent [A06 receive-lifecycle
audit](../audit/2026-11-01-receive-recovery.md) reproduces incomplete/idle
connection-slot exhaustion on its own frozen serving pin and assigns the
repair to the serve owner. This trim work does not close that defect or claim
availability under stalled peers; the combined application update did not
introduce a receive deadline.

Each of the three warm KHO tests preserves the exact 2-MiB named region at
`0x13ba00000`, FNV32 `6f9c9dc5`, then runs all four receiver workers.
The address reflects the guest PCI hole; RAM stays 4 GiB.
[Warm proof](dispatch/route/warm-kho.log).

## Still retained, and the hardware handoff

The four historical symbols (`do_mmap`, `handle_mm_fault`, `start_thread`,
`user_mode_thread`) remain absent; their old incoming call/metadata references
and the deletion commits remain in the [serving recipe](serving-rebase.md).
The clean series is scoped to x86-64/v6.18.57 with the reference configs;
new networking consumers/configs require link and actual payload validation.

[Remaining/shared symbols](dispatch/remaining-controls.json) still include the
generic kobject sysfs dispatch table/methods and outbound notifications.
Namespace/ownership callbacks retained in device/class types also need their
own consumer audit; retaining their pointers is not proof they are hardware
requirements. Object release is still needed for kernel lifetime management.

Generic Netlink still has compiled registration callers at
`drivers/acpi/event.c:149`, `net/core/netdev-genl.c:1192` and
`net/ipv4/tcp_metrics.c:1056`, in addition to its own controller.
The next cut must separate those frontend/notification roots from hardware
ACPI processing and kernel TCP metrics-cache allocation/update. In particular,
deleting all of tcp_metrics.c would also remove transport consumers.
No complete removal of every unused legacy frontend is claimed.

L1's real 5090 replay/decode proves RM operations on hardware; the dedicated
`modelos.nv_test=1` result is still absent from the shared GPU-owner records.
This lane did not access GPU hardware or its Workspace. The serve owner should
run [the exact existing hardware handoff](README.md#exactly-what-the-serve-lane-should-run)
under its ownership lock, preserving its firmware/application configuration
and recording the actual source pins. Expected dedicated acceptance:

```text
MODELOS_NVTEST PASS launches=1025 wraps=1 output=0x4d4f534b completion=1025 cleanup=ok cpl=0 mm=none
```

Fixture PASS, GPU SKIP and L1 decode are distinct evidence.
Scheduler/kthreads/workqueues, kernel mappings/allocation, PCI/DMA/IRQ and
firmware retain worker/modified-RM consumers; page tables, APIC, timers and SMP
retain physical execution consumers. The main report keeps their call-site
classification. Quote 49 selects Qwen DPS as the reference engine for performance work.
This CPU FP32 fixture remains a functional/source-size experiment.
