# Removing the remaining Generic Netlink consumers and framework

The canonical source pin is [`c32c72bb350c2b291bf7e1928dfd46188e01a14e`](https://github.com/yunwei37/linux/commit/c32c72bb350c2b291bf7e1928dfd46188e01a14e),
branch `modelos/v6.18.57`. NVIDIA remains the tested
`194190ef8111df5b95eee594b8750afa2646b03f` pin. The public source manifest exports
**23 core commits / 24 with receive-only KHO**, independently applied to v6.18.57.
[Series application](genl/series-application.json), [source/publication proof](genl/publication.json),
[application recipe](serving-rebase.md). Sources are maintained only in the fork.

## Consumer decisions and source boundaries

- [families `3b79ee48c80c`](https://github.com/yunwei37/linux/commit/3b79ee48c80c48117221ad2deb5c2de917aa322e).
- [acpi `5998ade93549`](https://github.com/yunwei37/linux/commit/5998ade9354979965fb4d65640b5f3a255a1479c).
- [framework `6107b8db66a7`](https://github.com/yunwei37/linux/commit/6107b8db66a7ea84b9a9eaf6b03acd2d8ad8d756).

1. **Netdev and TCP metrics presentation.** `netdev-genl.o` and its generated
   operation table are omitted. TCP metrics Netlink fill/dump/delete/family
   registration is excluded; the actual TCP metrics hash/cache, allocation,
   per-net lifetime and `tcp_metrics_flush_all` remain. Page-pool list/xarray,
   refcount and memory-provider checks remain, while presentation and event calls
   are excluded. [Virtio statistics reader/assignment evidence](genl/stat-consumers.json)
   shows that all `net_device.stat_ops` reads are in the removed Netlink unit.
   The selected virtio driver therefore loses its three query callbacks,
   vtable and assignment. No aggregation helper is relocated or stubbed.
   Other drivers' assignment sites are listed, not runtime-qualified here.
2. **ACPI userspace events.** `drivers/acpi/event.c` loses the Netlink producer,
   family, initcall and its NET=n no-op variant. Eighteen source files are
   specialized; the caller map lists 23 excluded event calls plus the hot-event
   callback. [Exact call sites](genl/call-sites.json) are authoritative. The
   kernel blocking notifier chain, AC/battery hardware state updates and
   `thermal_zone_device_critical` remain. The ACPI `.hot` callback was only an
   event producer, so its function and pointer are excluded. No empty replacement
   is added. `pwr-mlxbf.c` is unselected in all reference configs; enabling that
   platform/COMPILE_TEST driver requires a consumer port. This is not an assertion
   that every possible Linux configuration is supported.
3. **Generic Netlink framework.** With the enabled netdev, TCP metrics, ACPI and
   previously removed thermal/controller clients gone, `genetlink.o` and
   `policy.o` have no remaining consumers in these images. Their entire build
   roots are omitted for `MODELOS_KERNEL_ONLY`. Normal Linux keeps the original
   units. The raw-Netlink request/dump/ACK block and GENL-specific destructor
   accounting are also excluded: the former was the remaining policy-dump
   reference and the latter referenced GENL socket counters. No enabled input
   callback remains to consume them. A further link exposed the unconditional
   `sock_diag` per-net receive root even with INET_DIAG=n. Its request dispatch,
   registration, Netlink socket, event workqueue and diagnostic helpers are
   excluded too. Socket release directly uses the existing `sk_destruct`; the
   generic `__sock_gen_cookie` implementation remains available to real kernel
   consumers. [Request-root evidence](genl/request-roots.json). Raw `af_netlink.o`
   is still retained by rtnetlink/device-event call sites;
   this cut does not claim removal of all Netlink or sysfs code.

All cuts use the existing kernel-only option. There is no new configuration
switch, panic path, ABI emulation or compatibility stub. Ordinary Linux retains
its original source branches.

## Measurements

| Profile | bzImage before → after (bytes) | ELF before → after (bytes) | Sized symbols before → after |
| --- | ---: | ---: | ---: |
| modelos-trim-cpu | 623616 → 623616 | 10986688 → 10986544 | 8837 → 8836 |
| modelos-trim-cpu-rust | 623616 → 623616 | 10988032 → 10987888 | 8846 → 8845 |
| modelos-serve-rebase-probe | 951296 → 939008 | 10284320 → 10277352 | 14265 → 14112 |
| modelos-trim-nvidia-gpu | 7398400 → 7398400 | 24930624 → 24930472 | 32861 → 32860 |
| modelos-kho-receiver | 627712 → 627712 | 10988960 → 10988816 | 8883 → 8882 |
| modelos-kho-nvidia | 7398400 → 7398400 | 24932944 → 24932800 | 32906 → 32905 |

| CPU service step | bzImage delta (bytes) | Sized-symbol delta | Active main-source-position delta |
| --- | ---: | ---: | ---: |
| families | -8192 | -85 | -1472 |
| acpi | 0 | -3 | -82 |
| framework | -4096 | -65 | -1705 |

- modelos-trim-cpu: 179676 → 179654 active main-source positions.
- modelos-serve-rebase-probe: 304710 → 301451 active main-source positions.

[The single three-stage summary](genl/summary.json) contains all six profiles,
ELF/config hashes, section sizes, source/input counts and changed main-source
positions. [Archive input groups](genl/inventory.json) separately account Linux
and NVIDIA inputs. Pre-link LLVM object bytes include IR/metadata and are not
resident code size. Full selected source lines include inactive source branches;
preprocessed main-source positions exclude headers and precede final-link GC.
Bloat-o-meter reports are linked in each stage directory. Compression alignment
can hide real source/ELF changes; unchanged bzImage size is reported as such.

Final receive-only KHO cost relative to the matching no-KHO image:

- modelos-trim-cpu: 4096 compressed bytes, 2272 ELF bytes, 46 sized symbols.
- modelos-trim-nvidia-gpu: 0 compressed bytes, 2328 ELF bytes, 45 sized symbols.

KHO restore still uses its direct reserved-memory/page-reference path and
requires no migration, user rmap, LRU, CMA, user VMA or producer loader. The exact
2-MiB region at `0x13ba00000` retains FNV32 `6f9c9dc5` through each warm handover.
See the [receiver implementation/history](kho/README.md).

## Validation and limits

After **each** cut: all six profiles build; five cold KVM boots reach four busy
workers at CPL 0, `mm=none` and 20 seconds, with kthread stop/return 37; Rust
executes its built-in entry; entry audits find no historical user entry symbols
or syscall/sysret/sysenter/sysexit instructions. Kernel IRET remains for IRQ/NMI
return; the default CPU-user GDT descriptors are zero. This static audit is not
a runtime transition counter. The CPU TCP image additionally runs five exact
64-token Qwen3-0.6B outputs (320/320), four concurrent requests plus cancellation,
100 lifetime requests and zero-budget rejection. Final counters are 115 admitted,
115 released and zero active/live/arena/user tasks; the test exits its own VM.
Warm KHO and both built-in RM links pass. Each stage has cold/warm logs,
client results, hashes and bloat reports: [families](genl/families/validation.json),
[ACPI](genl/acpi/validation.json), [framework](genl/framework/validation.json).

An initial final-link failure exposed the ACK/policy and GENL-destructor roots;
those request-only bodies and the subsequent sock_diag receive root are
excluded, then the complete final-source checks rerun.

Normal-Linux **object** controls compile the netdev/TCP/virtio, ACPI and Generic
Netlink code with specialization off, and verify the original symbols. They are
not full normal-Linux boot tests. [Controls](genl/normal-controls.json).
A separate PAGE_POOL=y kernel-only control compiles `page_pool.o` and
`page_pool_user.o` with no undefined GENL/event references; GVE/PCI_MSI is only
used to select the hidden option in this object test, not added to shipped guests.
[Receipt](genl/pool-control.json). An initial forced PAGE_POOL=n object test was
invalid and was replaced with this correctly selected control. An initial virtio
link failure exposed the statistics vtable root; the attempted helper relocation
was reverted before final testing. Only final-source results are published.

The common baseline includes the serving owner's application revision `208ee80f8861`.
Before the first source commit, upstream added default-off DPS/PCI/KHO payload
paths; all six configs keep them disabled. [Inactive-upstream proof](genl/inactive-upstream.json).
The source-only export intentionally excludes these application commits.
Public-pin C is rebuilt and booted again; artifact identity is measured rather
than inferred. The public C artifact is **not byte-identical**: its printed
build counter/time is #25 at 05:31:36 UTC, versus candidate #24 at 05:03:19 UTC.
Sizes, symbol counts, sections and config hash are equal. This is not a clean
reproducible-build result or an exhaustive attribution of every binary difference.
The publication receipt records any transport fallback and both
fork heads, without rewriting public history.

The four historical symbols `do_mmap`, `handle_mm_fault`, `start_thread` and
`user_mode_thread` stay absent. Their original incoming references and exact
source exclusions remain in [the serving port map](serving-rebase.md#what-retained-the-four-historical-serving-symbols).
This finite symbol audit does not assert that every residual diagnostic or
control frontend is removed. Remaining actual symbols are listed in
[the consumer inventory](genl/remaining-controls.json): generic kobject sysfs,
outgoing rtnetlink/device events, kernel sockets/TCP/cache and hardware lifetime.
The outgoing notification roots are candidates for the next cut; their presence
is not evidence of a live userspace reader or a hardware requirement.

No GPU hardware was accessed. Real L1/DPS execution is distinct from the dedicated
`modelos.nv_test=1` store/wrap/cleanup acceptance, which remains the serve owner's
handoff unless its report provides this exact result:

```text
MODELOS_NVTEST PASS launches=1025 wraps=1 output=0x4d4f534b completion=1025 cleanup=ok cpl=0 mm=none
```

The bounded FP32 CPU fixture is functional/size evidence, not the chosen Qwen DPS
GPU performance baseline, NVFP4 qualification or disk/expert-offload acceptance.
Passing the normal client does not establish resilience against incomplete/idle
connections; the independent receive-recovery audit and serving-owner fixes must
be evaluated separately. No serving implementation is modified by this lane.

Before the ModelOS commit, `git pull --rebase` rejected another lane’s dirty
test reports. A fetch plus `merge --ff-only` confirmed main was already current;
only trim paths are staged, preserving that work. [Sync receipt](genl/main-sync.json).
