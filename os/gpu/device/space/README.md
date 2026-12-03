# Private GPU domain

`Space::new` is the resource entry from an actual completed `Restore`. It
retains one MMU owner and charges its metadata in the original ObjectMemory.
It walks live PTEs, excludes inherited/protected VA ranges in the existing
AddressReservations, and admits only the original acknowledged VRAM grant.
It never reconstructs a private domain from model names or captured addresses.

BAR1 is not this private domain. `Space::prepare` currently takes only its
private MMU/root; it neither owns the BAR VAS nor calls `PageTables::map_bar`.
The latter's only caller is `tests/gpu_bar.rs`. Its Resource also combines
exclusive GPU BAR1/PDB ownership with an NVMe-domain route. Separating those
responsibilities lets a GPU-only handoff proceed without an NVMe route once
the real producer transfer is wired. A CPU BAR address is not a peer bus address.
See `gpu/bootstrap/README.md` for the producer and retained driver source
locations that still lack a completed BAR1 handoff. No BAR mapping or
hardware gain follows from the existing host tests.

`reserve`, `allocate`, `map` and Pending::finish use the same broker, Memory,
PageTables and invalidation sequence. Failed/pending mappings retain original
VA tickets and Object pins; Mapped borrows the original Mapping. Allocation
and a PTE fence do not initialize bytes or publish model Ready.

Depends on actual Booted/System/Claim/MMU ownership and canonical Memory.
Run the touched gpu_mmu and mapped-bootstrap CPU tests plus kernel-feature
check in the sole canonical target. The actual entry consumer still requires
guest evidence; metadata/kernel symbols do not qualify physical mapping or
NativeAcceptance. Model Image, code/weights/KV and Channel activation follow.
