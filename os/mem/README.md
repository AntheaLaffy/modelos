# Model memory

`ObjectMemory` owns physical model allocations and their generation/version
pins. `RangeAllocator` and `AddressReservations` are the same range/ticket
mechanism for backing bytes, GPU VA domains and logical KV token domains.
Devices own mapping, DMA and completion; Memory owns publication and reuse.

`state` contains the canonical Version/Commit and schema codec. `state::kv`
owns one actual KV Object and private Request spans, using the existing broker
and original Object pins. It tracks pending appends without early Version
publication. It allocates no second page table, cache or transport. Metadata
capacity is explicitly caller-charged; it is not a fixed model batch size.

`prefix` owns the one radix/snapshot path. `placement` holds migration policy
metadata; existing Moves keep both tiers charged through the provider fence.
Shared identities, Request handles and range values come from `os/resources`.
No Model/kernel math, device polling or independent Request loop lives here.

Run the `kv_reservations` integration target and the scoped `memory::state`
Cargo tests through `os/Cargo.toml`, with output in mtp-build/cargo. CPU tests
exercise actual Object/lease/state metadata with simulated device fences.
Physical initialization, mapping/transfer visibility, activation and served
prefix reuse still need actual device/boot receipts and remain unfinished.
