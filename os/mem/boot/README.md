# Boot RAM scope

Imports the system Image's original RAM placements into the existing
`ObjectMemory`; it does not initialize bytes or add another allocator.

The public interface is `memory::boot::Scope`. Its dynamic caller-charged
`Slot` storage follows `BootCatalogue::ram_count`. Import validates complete
geometry/kinds before reservations. Each original Object gets its same-table
pin. Admission failure returns the partial owner for explicit rollback.
Readers borrow original pins; retire returns storage only after the table
allows every free. Unknown/draining consumers keep their ownership.

Depends on the immutable system Image catalogue, shared Object identities and
the canonical Memory range allocator/pins. Internal payloads retain their last
sector padding; external model disks do not turn into RAM reservations.

Run `cargo test --manifest-path os/Cargo.toml --test boot_memory` with the sole
`CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo` and Workspace build leases.
CPU tests cover actual allocator ownership, not physical DMA/bootstrap fences.

`Scope::payload` binds the original whole read-only system namespace and target
pins into `copy_range`; `Load::node` feeds the existing DiskDevice/Step. Both
pins remain borrowed until the exact whole Step drains. `Load::fenced` rejects
empty/early/wrong/cancelled Steps and returns only a disk fence observation;
actual CPU alias visibility, logical payload CRC and GPU boot still follow.
