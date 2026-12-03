# Private GPU domain

`Space::new` is the resource entry from an actual completed `Restore`. It
retains one MMU owner and charges its metadata in the original ObjectMemory.
It walks live PTEs, excludes inherited/protected VA ranges in the existing
AddressReservations, and admits only the original acknowledged VRAM grant.
It never reconstructs a private domain from model names or captured addresses.

BAR1 remains separate from the private compute domain. `Space::prepare`
reads the actual BAR1 instance and PDB through the retained BAR0/MMU port,
maps the PCI-sized aperture uncached and discovers free 2 MiB intervals from
its live VER3 tables. Existing leaves and small-leaf directories remain
reserved. Only the acknowledged owner VRAM extent is assigned to these gaps;
no full installed-VRAM identity window is assumed. BAR table Objects and CPU
mapping stay with Space through reset. `bar_ready` advances mapping, MMU
completion and bounded PTE readback on existing activation passes.

Code activation writes fresh module Objects through those segments and drains
posted CPU stores before first GPU use. Its previous retained RAM DMA source,
command buffer and upload Op are gone. CPU BAR addresses grant no NVMe peer
route or GPU cache-visibility fence. PeerDma still requires a separately
qualified DMA-domain BAR base and visibility implementation. The current
platform lacks a passthrough NVMe; see `docs/design-status.md`.

`reserve`, `allocate`, `map` and Pending::finish use the same broker, Memory,
PageTables and invalidation sequence. Failed/pending mappings retain original
VA tickets and Object pins; Mapped borrows the original Mapping. Allocation
and a PTE fence do not initialize bytes or publish model Ready.

Depends on actual Booted/System/Claim/MMU ownership and canonical Memory.
Run the touched gpu_mmu and mapped-bootstrap CPU tests plus kernel-feature
check in the sole canonical target. The actual entry consumer still requires
guest evidence; metadata/kernel symbols do not qualify physical mapping or
NativeAcceptance. Model Image, code/weights/KV and Channel activation follow.
