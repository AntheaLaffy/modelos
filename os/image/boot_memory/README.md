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
pins remain borrowed until the exact whole Step drains. After observing that
completion, the owner calls `Load::checking` with the coherent CPU alias;
logical payload CRC and GPU boot still follow.

This module belongs to Image activation: it consumes Memory mechanisms and
Engine fences. The Memory allocator does not depend on the Engine Step.

After that exact whole-Step fence, `Load::checking` borrows the original target
and its coherent CPU alias directly. Each advance checks at most 4KiB of logical
bytes; finish refuses early/bad CRC and returns the original pin, descriptor and
bounded byte view together. Transport sector padding is retained but never
checksummed. The CPU fixture explicitly simulates its DMA/CPU alias boundary.
