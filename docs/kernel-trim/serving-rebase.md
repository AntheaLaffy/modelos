# Applying the deletion series to the serving kernel

The canonical public pin is Linux
`43bb13fd35c3e68d3c088dcc34b60584c10ed4da`, branch `modelos/v6.18.57`;
NVIDIA is `194190ef8111df5b95eee594b8750afa2646b03f`.
Kernel-only networking is the independent source commit `80f07dc95126`;
`096922622e98` omits the unused syscall/UID-overflow compilation unit.
The full fork also preserves the serve lane's CPU/GPU application and later
L1/KHO updates. No history was force-pushed or rewritten after publication.
[Actual measured-source/provenance equivalence](bus-attributes/publication.json).

The final CPU-serving image also excludes VFS/user-VMA printf dispatch and
tables, synthetic event input, public Netlink socket addressing/creation and
Thermal Netlink management, Generic Netlink controller queries and bus/driver
sysfs bind/probe/dispatch callbacks, device/class sysfs dispatch, Generic Netlink
receive/hooks and rtnetlink commands, netdev/TCP metrics presentation, ACPI
userspace events, Generic Netlink/policy build units and raw request/dump/ACK
and socket-diagnostic roots, generic kobject dispatch, uevent producers and
thermal sysfs/user-threshold roots and PCI/platform/bus user-attribute roots.
TCP caches, socket destruction, page-pool lifecycle,
physical page/GFP diagnostics and kernel thermal control remain. It passes entry/user-MM audits and real 320-token/concurrency/
lifetime acceptance. Its size is **934912 bytes**.
[Final results and exact artifact hashes](bus-attributes/combined-measurements.json).
The older final-link failure was a consumer-port problem, not evidence
that CPU user VMAs were necessary. [Historical missing-symbol list](continuation/serving-port-result.json).

## What retained the four historical serving symbols

This evidence is for the test lane's archived serving ELF, SHA-256
`802c0c848d5289d387de02d4f6226f5402198209b6f855ae9c166ad1ab6a9c43`,
not a claim about any unmeasured later image.
[Direct call disassembly](kho/serving-four-symbol-refs.json) and
[prelink relocation evidence](continuation/serving-retention-relocations.log).

| Retained symbol | Incoming reference in that ELF/input | Deletion in the complete series |
| --- | --- | --- |
| `do_mmap` | `vm_mmap_pgoff` calls it | `73ae10c61`: exclude user mmap/memory/GUP compilation units and the wrapper |
| `handle_mm_fault` | `__get_user_pages` and `exc_page_fault` call it | `73ae10c61`: exclude memory/GUP and the CPU user-address-fault branch |
| `start_thread` (109 bytes) | No direct call found; `.export_symbol`/`.discard.addressable`, `.altinstructions` and `__ex_table` reference it | `53f3f30bd`: exclude user CS/SS frame construction and its export |
| `user_mode_thread` (83 bytes) | No direct call found; `.ibt_endbr_seal` references its text | `53f3f30bd`: exclude the user-clone wrapper; retain `kernel_thread` |

The historical syscall-entry patch alone is insufficient. Metadata can keep
uncalled code alive under `--gc-sections`; a runtime task count cannot prove
that code was removed. Apply the remaining source specialization and audit
the actual final image. Never relax the four-symbol check to accept an image
that only happens not to call the retained user code.

## Clean series, without a second implementation copy

The public fork maintains **commit IDs**, not another set of edited patch files:

- `tools/modelos/trim-series`: twenty-seven ordered core commits on v6.18.57.
- `tools/modelos/export-trim-series.sh OUT [--with-kho]`: generate mail patches;
  `--with-kho` adds the independent receive-only KHO commit as patch twenty-eight.
- `Documentation/modelos-trim-series.rst`: public application instructions.

Both exports were applied to the upstream tag in isolated Git indexes, with
no worktree changes and no conflicts. [Final resulting trees, patch hashes and counts](bus-attributes/series-application.json).
L1 payload commits, unrelated documentation/defconfigs and later application
changes are not pulled into this source-only series. The NVIDIA integration
commit declares an optional built-in driver; CPU images need no driver tree.
The normal-Linux clone guard fix is included, so disabling specialization
still builds the ordinary producer used by the warm KHO test.

Example for an application-owned **clean** checkout (preserve existing dirty
checkouts/build outputs; do not reset them):

```sh
# Fetch the pinned branch with enough ancestry, not a one-commit snapshot.
git clone --depth=64 --single-branch --branch modelos/v6.18.57 \
  https://github.com/yunwei37/linux.git "$PORT"
git -C "$PORT" checkout 43bb13fd35c3e68d3c088dcc34b60584c10ed4da
# OUTSIDE the source/repository; exporter refuses a nonempty destination.
"$PORT/tools/modelos/export-trim-series.sh" "$SERIES"
# Optional alternative: "$PORT/tools/modelos/export-trim-series.sh" "$SERIES" --with-kho
# To reconstruct the source-only base instead of using the whole fork:
git -C "$PORT" switch -c serve-source-only 2ff600d29ee478d0a8d46ef8a58afb5e038fe692
git -C "$PORT" am --3way "$SERIES"/[0-9]*.patch
```

[The shallow-ancestry receipt](bus-attributes/shallow-ancestry.json) checks every exported
commit and parent by shortest parent-edge distance; depth 64 covers this exact
pin (minimum 55), independently of the total number of merge commits.

The fork's minimal configs are reference configs at the published pin; the
source-only reconstruction intentionally does not copy them. Use the ModelOS
full profile or read the desired minimal config from that pin, then merge the
application's actual kernel networking/driver options and run olddefconfig.
A general defconfig cannot simply enable MODELOS_KERNEL_ONLY while retaining
incompatible user facilities. This series targets x86-64/v6.18.57, not every
Linux version or architecture.

## Building the existing serving payload on the pinned fork

Prefer the whole pinned fork. It already contains the serve owner's
`init/modelos_serve/` sources and worker/network hooks. Do not apply the old
three-patch trim prefix or `serve-0001/0002` on top of it. The trim lane's
`kernel/build-network.sh` configures and builds those existing fork sources;
it does not copy or modify the serve-owned implementation. The temporary
source overlays used during the earlier port probe have been fully restored.

In a clean, application-owned checkout (preserve existing dirty checkouts):

```sh
# REPO is the ModelOS checkout; PORT is the intended clean kernel checkout.
. "$REPO/kernel/sources.env"
git -C "$PORT" fetch --depth=64 "$LINUX_URL" "$LINUX_BRANCH"
git -C "$PORT" checkout "$LINUX_COMMIT"
cd "$REPO"
LINUX_SRC="$PORT" BUILD_ROOT=/workspaces/build bash kernel/build-network.sh modelos-network
/workspaces/venvs/serve/bin/python -B kernel/test-network.py \
  --build /workspaces/build/modelos-network \
  --run-dir /workspaces/logs/trim-net-acceptance/NEW-UNUSED-RUN-DIRECTORY
```

The model path is `/workspaces/models/qwen3-0.6b/qwen3-bf16.bin` and the committed
reference revision is `c1899de289a04d12100db370d81485cdf75e47ca`. The existing
Qwen Makefile uses GCC-only `-mpreferred-stack-boundary=5`, so this CPU service
build uses GCC 14.2.0, not Clang. Core C/Rust/RM profiles use Clang/LLD 19.1.7;
Rust uses the system Rust 1.85.1. Keep these toolchain/config differences when
interpreting image sizes. The port is not a claim that the historical larger
serving config differs only by source deletions.

The test is temporary CPU evaluation: four vCPUs, 4 GiB, no GPU/initrd/guest
disks, Pod-loopback TCP only. It reuses the canonical client, preserves its
checks, writes only its own new run directory and quits its own VM through QMP.
Its recorded functional rate samples are not a performance comparison.

## Applying only the source series to another application

The export recipe above is independently checked: **26 core patches, or 27
with receive-only KHO**, apply on the upstream tag. It includes the kernel-only
TCP/socket/iterator specialization, not the L1/LLM application or the parallel
architecture metadata-GC change. Adapt the application's own privileged entry
and real config consumers; rebuild and audit its final ELF. Do not copy the
whole historical `init/modelos.c` over newer lifecycle/KHO/application hooks.

The historical serving prefix produced exactly tree
`7b458e25969df2d3b8f108a5f1762fb83a147165` at `915f1376a`.
[Equivalence proof](continuation/serving-prefix.log).
The earlier application-only three-way probe found conflicts in `init/Kconfig`,
`init/Makefile` and `init/modelos.c`; [the archived merge result](continuation/serving-rebase.log)
retains that history. When carrying a different application's entry onto the
series, preserve the current kthread stop/return-37 probe, its kernel-only task
name helper and all required application worker/prepare/listener hooks.

The actual network consumer closure is now implemented: socket ownership uses
RCU without sockfs/files; kernel iterators/checksum-copy remain; user MM/GUP,
file ioctls, poll/splice, user ancillary transport and signal/zero-copy branches
are excluded. Virtio ethtool/RSS callbacks live outside the user ioctl unit.
Static IP still consumes `devinet_ioctl` and `ip_rt_ioctl` with kernel objects.
[Consumer relocations and source accounting](network.md),
[latest Netlink/diagnostic cuts and source/config boundaries](genl.md).
Never solve a new link failure by silently enabling user memory or exec again.

Every new image must pass the common entry audit (including all four symbols),
broader family accounting and its actual payload acceptance. The final trim
CPU service and post-removal RAM handover pass; GPU execution belongs to the
serve lane. The separate `modelos.nv_test=1` 1025-launch entry still requires its
owner's explicit hardware log using the main report's bounded runner.

The earlier [kobject/thermal source-root report](notifications.md) includes exact
consumer evidence and a matched real-core thermal probe, separate from GPU
hardware acceptance. Raw route notifications and other attribute metadata still
need source ports; do not restore user MM to satisfy a new consumer.

The current [PCI/platform/bus attribute cut](bus-attributes.md) extends the export
to 27 core / 28 with KHO; use its publication and combined-source receipts.
