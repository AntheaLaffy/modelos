# GPU page tables

`PageTables` maps retained Memory Objects into the GPU address space. The one
`Hardware` interface supplies table access and asynchronous MMU completion.
`mmu` implements it over the actual BAR and charged RAM tables. `bar` retains
an independently qualified peer aperture; `demand` validates initialized backing
before first-touch mapping/replay.

Dependencies are Memory Objects, the GPU fault descriptor and the hardware
register interface. This module neither schedules Requests nor creates another
allocator or data transport. A simulated MMU fence proves no physical replay,
peer DMA or first-touch behavior.

Use the `gpu_mmu`, `gpu_bar` and `gpu_demand` Cargo test targets, plus
`cargo test --lib gpu::page_tables`, in `os/Cargo.toml` with the canonical
Cargo target directory. Actual
hardware qualification is recorded separately with its guest receipt.
Mapping tests exercise retained backing through `ObjectMemory::free` and pool
retirement, including release and remapping after the MMU fence.
