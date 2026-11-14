# Model objects and memory

`mod.rs` is the single ObjectMemory implementation for RAM, VRAM and disk.
Core and the freestanding role import it from here; there is no copied
allocator in Core. Object IDs carry namespace/generation and all allocations,
reader pins and pending physical Moves belong to this owner.
The C binding is `mem.h`; the Object ID and physical Tier have one definition
here. RAM is 0, VRAM 1 and disk 2. Cache preference order and displayed source
counters are explicit and never reinterpret those physical IDs.

`placement/mod.rs` supplies the non-owning residency/Select and batched
publication ABI in `placement/placement.h`. It never allocates backing or
submits a copy. Begin validates the entire batch before excluding readers;
finish publishes every target only after the common data and mapping fence.
Reader epochs cannot wrap. Unknown completion keeps the Op and both extents.
Image-less table/count groups remain valid for Move, while Select needs Image
geometry. Policy preferences and observations are table data.

`prefix/mod.rs` owns exact-token checkpoint indexing, tier accounting and
restore receipts/statistics. Engine imports these types from Memory; it does
not declare another source tier or receipt.
Its keys include every running/draft dependency independently of consumed
main input position. It borrows actual backing reservations and transport
fences; it is not another allocator or byte transport. Physical disk movement
belongs to the existing disk device, and compute/transfer scheduling to Steps.

## Residency integration

`placement/placement.h` defines Image geometry, source extents, device tier measurements,
Instance residency, and the four Select variants. The owner supplies storage;
there is no model count, member count, allocation or policy on the Select path.
The table contains both CPU addresses and GPU-visible operands. Its optional
`table_va` describes a mapping owned by the caller, not an implicit mapping.

The routed-data adapter binds layer/member geometry from its Image and exports
GPU slots from this table. The native provider binds its owned Tensor and KV
backings and resolves their device addresses through the same Select API.
The `serve/offload/residency` format/RAM-reader adapter retains the production
CPU dispatcher ABI; its residency storage is the shared table.

The routed cache publishes RAM addresses only when its source Move completes.
Eviction clears that member's RAM location and respects graph read leases;
CPU task completion alone does not release GPU operands. The Model maps separate large-page-aligned layer banks and publishes each
fenced device alias for the
production GPU-over-PCIe variant. Quotas use the sum of usable aligned
physical extents, rather than requiring the entire tier to fit in the largest
free extent. Backing descriptors carry independent Object IDs and aliases.
Promotion and demotion publish through the
same table. Slot/offset views for the production dispatcher are rebuilt at
placement publication rather than at every layer. These integration changes
have host coverage; whole-bank residency and the PCIe path still need device
qualification.

`move.h` gives an owner one transaction over any number of members, including
members of different groups. ObjectMemory reserves the physical destinations.
`begin` retains the old locations and excludes new readers. The device owner
posts copies and continues independent work. Only after both data and mapping
fences does `finish` publish the complete set and advance its epochs. A fenced
failure keeps the old locations. An uncertain failure keeps the transaction
active and retains both backings. Reader leases exclude relocation until the
last dependent CPU/GPU reader fences.

Expert swaps use one transaction for promotion and demotion. Native Tensor/KV
relocation uses the same transaction around its existing copy and MMU Ops.
Expert exchange downloads the victim then uploads the new member in one
ordered CE pushbuffer with a single final SYS release. Its CPU commit and
both publications follow that fence. Native Tensor/KV mapping relocation still
submits objects separately; copy/compute overlap and larger multi-member
batches remain to be integrated.

`policy.h` defines owner-side `fill`, `observe`, `plan`, `route`, and `batch`
hooks. Policies borrow counters between Steps and never run inside Select.
Recency and decayed-frequency scores feed one replacement planner in `policy.c`. Its
compatibility rows come from group geometry, and its copy budget counts both
sides of a replacement. The Image selects the resident-tier preset from the source engine: adaptation
every four windows, at most 96 exchanges, count decay 0.7, minimum gain 1.5.
Counts use Q32 history and accumulate between adaptations; observation and
planning run only after the graph fences. Recency remains an available score
source. Profile fill is still in the adapter; prefetch, measured-cost routing
and request batching remain to move into implementations here.

Remaining integration includes Image serialization of group extents, a mapped
full residency table for device programs, larger batched copy backends, boot-measured
tier costs, changing policy at a drain, and Select trace/replay. The current
providers continue using ObjectMemory's actual physical admission. No guessed
bandwidth or latency is used to make a routing decision.

Host tests link the actual Rust mechanism through its C ABI with two independent group shapes,
all four Select variants, leases, cross-group publication, fenced failure,
duplicate-member rollback, row-compatible planning and a real copy budget.
These tests do not qualify device arithmetic or a performance improvement.


The adjacent placement contract links production Rust and the existing C
placement policy. It covers independent group shapes, all Select variants,
reader lifetimes, whole-batch publication/failure, aliased table entries and
epoch exhaustion. The ObjectMemory unit checks run through Core's ordinary
Cargo tests. These establish CPU ownership contracts, not GPU arithmetic or
physical NVMe cache writes.

Versioned model state is owned by `state/mod.rs`, with public C interfaces
`state/checkpoint.h` and `state/commit.h`. Pure layout and Commit code have
moved out of the GPU directory; CE transfer stays in the GPU adapter. See
`state/README.md` for its single runtime assembly and lifetime contract.

`mos_group_pin` borrows a published placement epoch without choosing an
execution variant or asserting that its payload is already readable. This
also protects disk-only source records. Metadata pinning does not record
usage; Select's existing acquire uses the same pin and retains its original
explicit observation. Moving records, reader overflow and aliased epoch
outputs fail before mutation; release still requires the exact live epoch.

`mapped.rs` owns one charged RAM Object and its GPU VA/mapping, using the
existing ObjectMemory and MMU ports. Post/poll/retire contain no wait loop.
Cancellation drains an accepted map and its unmap fence before releasing VA
and physical bytes. Missing tickets retain ownership for recovery. A caller
must join every compute/copy user before starting retirement.

Suspend drops a mapped RAM Object's GPU mapping only after its actual unmap
fence, then releases its VA while preserving the Object generation and every
payload byte. Resume maps that same Object with a fresh lease and waits for
its MMU fence. Consumers rebind addresses afterwards; no initialization or
copy is implied. A suspended Object can be retired directly without a second
unmap, while a pending suspension still owns its fence.


A suspended mapped snapshot can relocate through its original ObjectMemory
and Step disk owner. Its CPU pointer is unavailable while either source or
destination belongs to an unfinished Move. Write/flush publication releases
RAM; read publication resolves a fresh RAM pointer from that same Object
generation, then a separate GPU mapping fence permits frame rebinding. Disk
retirement frees its actual tier directly. Unknown transfers cannot retire or
resume; a fenced failed transfer preserves its original location.
