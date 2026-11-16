# Private GPU domain

`Space::new` is the resource entry from an actual completed `Restore`. It
retains one MMU owner and charges its metadata in the original ObjectMemory.
It walks live PTEs, excludes inherited/protected VA ranges in the existing
AddressReservations, and admits only the original acknowledged VRAM grant.
It never reconstructs a private domain from model names or captured addresses.

`reserve`, `allocate`, `map` and Pending::finish use the same broker, Memory,
PageTables and invalidation sequence. Failed/pending mappings retain original
VA tickets and Object pins; Mapped borrows the original Mapping. Allocation
and a PTE fence do not initialize bytes or publish model Ready.

Depends on actual Booted/System/Claim/MMU ownership and canonical Memory.
Run the touched gpu_mmu and mapped-bootstrap CPU tests plus kernel-feature
check in the sole canonical target. The actual entry consumer still requires
guest evidence; metadata/kernel symbols do not qualify physical mapping or
NativeAcceptance. Model Image, code/weights/KV and Channel activation follow.
