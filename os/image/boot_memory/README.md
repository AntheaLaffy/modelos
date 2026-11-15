# Boot RAM scope

The Image activation binding imports its original RAM placements into the existing
`ObjectMemory`; it does not initialize bytes or add another allocator.

The public interface is `image::boot_memory::Scope`. Its dynamic caller-charged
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
The actual-header case also needs `MODELOS_SYSTEM_IMAGE` set to the one current
system Image from the canonical build receipt. Otherwise it reports that this
case was not run. CPU checks do not prove physical DMA/bootstrap fences.

`Scope::payload` binds the original whole read-only system namespace and target
pins into `copy_range`; `Load::node` feeds the existing DiskDevice/Step. Both
pins remain borrowed until the exact whole Step drains. `Load::fenced` rejects
empty/early/wrong/cancelled Steps and returns only a disk fence observation;
actual CPU alias visibility, logical payload CRC and GPU boot still follow.

This module belongs to Image activation: it consumes Memory mechanisms and
Engine fences. The Memory allocator does not depend on the Engine Step.

After that exact whole-Step fence, `FencedLoad::checking` admits the same
Object generation/extent and an actual coherent CPU alias. Each advance checks
at most4KiB of original logical bytes; finish refuses early/bad CRC and retains
the original pin. Transport sector padding is retained but never checksummed.
VerifiedPayload exposes the original view, not a second payload copy or GPU
Ready. The CPU fixture explicitly simulates its DMA/CPU alias boundary.
