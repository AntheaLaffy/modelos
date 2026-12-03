# CPU MMIO mappings

## What it is

The one CPU direct-map mapper shared by NIC, NVMe and GPU resource factories.
The public interface is `mmio::map_resource` in the kernel, backed by `map`.

Before mutation it admits actual physical identity, PAT compatibility and
whole 2 MiB leaves without usable RAM. It demotes affected 1 GiB entries using
aligned, charged/pinned Objects from the SAME Memory table. No static PMD pool
or second physical allocator remains. Each intrusive PMD record retains one
MemoryRegion; published roots locate the same pinned tables directly, without
a second software list of live table addresses. The actual all-core cache/TLB rendezvous
must finish before a Mapping is returned. A failed publication or fence retains
every possibly visible page-table owner.

## Public interface

`mmio::map_resource` in the kernel build, backed by `map`.

## Depends on

Depends on the actual CPU root, canonical Memory, E820, per-core PAT and the
existing processor mailbox/IPI wake path. It grants no PCI claim, peer route,
GPU fence or model Ready. Callers must quiesce affected aliases/users first.

## Test

Run `cpu_mmio` via os/Cargo.toml in `/workspaces/core/mtp-build/cargo`. CPU
fixtures simulate PUD/PMD visibility, cache flush and remote acknowledgements;
only actual device first use can qualify physical mapping and IPI behaviour.

The real processor mailbox and CPU tests share the same atomic rendezvous
generation logic. Each actual core performs cache/TLB maintenance before its
release acknowledgement; the idle recheck prevents a lost wake. Old/foreign
acknowledgements or counter wrap cannot grant completion. Privileged hardware
maintenance and IPI delivery still require physical qualification.
