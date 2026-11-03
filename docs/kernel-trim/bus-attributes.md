# Removing PCI, platform and bus user-attribute roots

The rebuild pin is Linux [`43bb13fd35c3e68d3c088dcc34b60584c10ed4da`](https://github.com/yunwei37/linux/commit/43bb13fd35c3e68d3c088dcc34b60584c10ed4da),
branch `modelos/v6.18.57`. The source cut is
[`8ca56117140a`](https://github.com/yunwei37/linux/commit/8ca56117140a596ef7050376c37563d590b472cf). NVIDIA stays at the
qualified `194190ef8111df5b95eee594b8750afa2646b03f`; the later driver branch head
is recorded separately and was not adopted. Implementation lives only in the fork.
The manifest exports **27 core / 28 with incoming-only KHO**, both applied to
v6.18.57 in isolated indexes. [Series proof](bus-attributes/series-application.json),
[publication proof](bus-attributes/publication.json), [serve-owner apply recipe](serving-rebase.md).

## Consumer decisions

`CONFIG_SYSFS` is off and the kernel-only image has no attribute reader. Three
live data/registration roots nevertheless retain callbacks and metadata:

| Source root | Retained chain | Change |
| --- | --- | --- |
| `pci_bus_type.drv_groups` | `pci_drv_groups → pci_drv_group → pci_drv_attrs → driver_attr_new_id/remove_id → new_id_store/remove_id_store` | Exclude the field, tables, parsers and callback definitions together. |
| `platform_bus_type.dev_groups` | `platform_dev_groups → platform_dev_group → platform_dev_attrs → modalias/numa_node` and visibility callback | Exclude the field, tables and their definitions. |
| `bus_add_device` / `bus_remove_device` | `driver_override_dev_group → driver_override_dev_attrs → dev_attr_driver_override → driver_override_show/store` | Exclude this optional group's registration, cleanup/error label and all its definitions. |

[Exact aligned ELF pointer bytes and holders](bus-attributes/before-pointers.json)
and [source decisions](bus-attributes/consumer-decisions.json) support these chains;
no inference is made from a name suffix alone. PCI and platform matching, static
and dynamic ID kernel APIs, override APIs, automatic binding, list/refcount
lifetimes, DMA and actual recovery code are unmodified. A preserved kernel API
can disappear from the ELF when it has no remaining caller; preservation does
not classify it as essential. [Actual remaining symbols](bus-attributes/remaining.json).

This is source exclusion under the existing kernel-only option, with no new
production option, panic fence or replacement stub. Ordinary Linux retains the
original bodies. Its SYSFS-enabled control compiles all three objects and defines
the original callbacks/groups. That is an object control, not a GPU hardware test.
Other attribute groups are still inventoried and require their own consumer cuts.

## Matched cut measurements

These before/after results use the same configs and application source on the
original tested base `93cac5643adfe623614d82bc511ed888fc7013ff`.

| Profile | bzImage before → after, bytes | Full ELF before → after, bytes | Sized symbols before → after |
| --- | ---: | ---: | ---: |
| modelos-trim-cpu | 623616 → 623616 | 10985144 → 10984776 | 8807 → 8799 |
| modelos-trim-cpu-rust | 623616 → 623616 | 10986496 → 10986136 | 8816 → 8808 |
| modelos-trim-nvidia-gpu | 7394304 → 7394304 | 24929040 → 24928344 | 32830 → 32814 |
| modelos-kho-receiver | 623616 → 623616 | 10987416 → 10987064 | 8853 → 8845 |
| modelos-kho-nvidia | 7398400 → 7398400 | 24931376 → 24930672 | 32875 → 32859 |
| modelos-serve-rebase-probe | 934912 → 934912 | 10272872 → 10271920 | 14007 → 13984 |

CPU service remains **913 KiB**, with **23 fewer sized symbols / 952 fewer ELF
bytes**. C/Rust remain **609 KiB**. The minimal CPU active main-source positions
fall by 74; CPU service falls by 151. Matched changed-unit preprocessing independently
finds −74 in C/Rust/CPU-KHO and −151 in RM/RM-KHO/CPU service.
[All-profile source-position proof](bus-attributes/cut-source-positions.json).
Raw selected input lines increase by 14/18
because the original normal-Linux branches remain behind the added exclusions.
[Full matrix, sections, config/ELF hashes and source-position changes](bus-attributes/summary.json),
[bloat-o-meter](bus-attributes/bloat.txt), [input groups](bus-attributes/inventory.json).
Full source lines include inactive branches; active positions exclude headers and
precede linker GC. ELF totals include symbol metadata. Archive object bytes can
include LLVM IR and are not resident code size. A zero compressed delta is not
zero code removal.

Every cut profile builds. Five 1-GiB/four-vCPU cold KVM guests reach four busy
CPL0/`mm=none` workers at 20 seconds; Rust entry and kthread return 37 pass. Static
entry audits retain neither the four historical user symbols nor CPU syscall
return instructions or default user GDT descriptors. Kernel IRET remains for
IRQ/NMI return. There is no runtime panic tripwire. The actual CPU client passes
five 64-token arrays (**320/320**), concurrent requests/cancel, 100 lifetime
requests and budget-zero rejection. Counters finish 115 admitted / 115 released,
with zero active/live/arena/user tasks. Warm KHO preserves the exact 2-MiB region
at `0x13ba00000`, FNV32 `6f9c9dc5`. RM links built in and its no-GPU fixture
passes with an explicit hardware SKIP.
[Validation/normal controls](bus-attributes/validation.json),
[cold excerpts](bus-attributes/cold-boots.log), [warm excerpts](bus-attributes/warm-kho.log),
[actual client arrays/counters](bus-attributes/serve-client.json).

The accepted clients do not establish recovery from incomplete or idle connections,
or a general GPU request-resource lifecycle.

## Current fork integration

The public parent advanced to `5f587cf1281b1d30a411dd08c3420bcf2873414c`, adding
command-phase/decoder accounting and optional GPU worker parking. No upstream
change was silently attributed to this cut. Exact preprocessor equivalence failed:
the CPU sample has a `__might_resched` diagnostic line argument 45→64 even with
the same 70 active source positions. The failed comparison remains recorded.
[Review](bus-attributes/upstream-review.json), [exact diagnostic](bus-attributes/preprocessor-difference.json).

All six combined-parent builds, five cold entry/worker checks, actual 320-token/
concurrency/cancel/lifetime acceptance and warm KHO were then run again before
publication. The three source-cut paths did not change upstream. The published
patch ID and tree are checked against the tested patch; public C is rebuilt and
booted again. Source/build stamps and actual artifact hashes are recorded rather
than inferred equal. [Combined measurements](bus-attributes/combined-measurements.json),
[combined validation](bus-attributes/combined-validation.json),
[combined client](bus-attributes/combined-serve-client.json),
[public receipt](bus-attributes/publication.json).

The incoming-only KHO cost on that combined source is:

- CPU: +0 compressed bytes, +2288 ELF bytes, +46 sized symbols.
- RM: +4096 compressed bytes, +2328 ELF bytes, +45 sized symbols.

No migration, user rmap, page LRU, swap or producer loader was restored. The
compressed CPU delta can be zero despite a positive ELF/symbol cost. The existing
[receiver configuration, commands and historical missing-symbol closure](README.md#kho-receiver-integration-2026-11-01)
remain applicable. [Original four-symbol retention and deletion map](serving-rebase.md#what-retained-the-four-historical-serving-symbols).
Depth 64 covers the export at this pin; its measured shortest-parent minimum is
55. [Ancestry proof](bus-attributes/shallow-ancestry.json).

## Artifact custody and limits

An initial shared-output attempt was excluded after an independent test process
was observed compiling into the canonical Rust directory. Only our own process
was stopped. The qualifying run rebuilt its baselines and candidates under a
private output root. All Linux archive inputs are inside that root; the explicitly
identified external input is NVIDIA's prebuilt RM core, with its hash recorded.
The completed old candidate ELF/bzImage/config bytes were copied and hash-checked
before rebuilding on the newer parent; those copies are not regenerated originals.
[Isolation/resource receipt](bus-attributes/output-isolation.json),
[original candidate custody](bus-attributes/original-candidates.json).

A transient ENOSPC interrupted the first private cache copy. Only our incomplete
828185093-byte copy was removed, then the complete baseline/candidate run passed.
No cited historical artifact or another lane's cache was deleted. No regeneration
of the coordinator's listed GPU/L2/perf deletions was needed for these trim claims;
the existing committed summaries/hashes remain their evidence, and missing raw
bytes are not represented as recovered. The later connection failure was on the
local Tailscale route; nohup work completed independently. Recovery used the
coordinator's unchanged ws.sh Cloudflare fallback. No network setting, node,
cluster, GPU or other Workspace was modified. No other agent was started.

The shared ModelOS checkout's foreign dirty files blocked the requested rebase.
A lane-private worktree based on origin/main was used, without stash/autostash.
The requested test commit `833e181` was verified already published as an ancestor of
remote main. Git identity follows that Workspace's existing commit identity.
[Publication/sync receipt](bus-attributes/main-sync.json).

This completes this interface cut, not all frontend removal. Outgoing route
Netlink, ACPI/PnP/virtio/cache attribute roots and potentially consumerless kernel
ID/override machinery remain candidates. Actual TCP routing/socket/virtio,
firmware/PCI/DMA/IRQ, worker scheduling, allocation and kernel page tables have
runtime consumers. Physical sensor/GPU behavior is not validated by a no-GPU link.
The FP32 CPU fixture proves functionality and size, not DPS/GPU performance,
precision/offload quality, or an advantage over the strongest same-boundary engine.

Dedicated RM store/wrap/cleanup acceptance remains pending in the inspected
serve-owner reports. L1/DPS correctness is a separate path. Only the GPU owner
should boot an RM-enabled image from the pinned fork/driver with
`modelos.nv_test=1 modelos.nv_gpu=0`, retaining image/config/source hashes and:

```text
MODELOS_NVTEST PASS launches=1025 wraps=1 output=0x4d4f534b completion=1025 cleanup=ok cpl=0 mm=none
```

A retained DPS-only executor does not run that RM allocation/cleanup test. This
lane did not access the GPU or its Workspace.
