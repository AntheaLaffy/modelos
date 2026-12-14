# GPU page tables

`PageTables` maps retained Memory Objects into the GPU address space. The one
`Hardware` interface supplies table access and asynchronous MMU completion.
A Mapping reads its Object identity from its retained lease. Pending maps and
Move updates retain the same `PendingUpdate` root/fence state; completed
Mappings carry neither a second Object identity nor an MMU root copy.
`mmu` implements it over the actual BAR and charged RAM tables. `bar` retains
BAR1 peer translations and BAR2 notification translations over the installed
roots. Free intervals accept VRAM or coherent RAM backing, preserve inherited
entries, and publish addresses only after MMU completion and PTE readback.
`demand` maps owner-initialized backing
before first-touch replay.

Dependencies are Memory Objects, the GPU fault descriptor and the hardware
register interface. This module neither schedules Requests nor creates another
allocator or data transport. A simulated MMU fence proves no physical replay,
peer DMA or first-touch behavior.

Use the `gpu_mmu`, `gpu_bar` and `gpu_demand` Cargo test targets, plus
`cargo test --lib gpu::page_tables`, in `os/Cargo.toml` with the canonical
Cargo target directory. Actual
hardware qualification is recorded separately with its guest receipt.
`--disable-large-pages` builds `no-large-pages`: managed model mappings use
4 KiB leaves, including first-touch mappings. Physical backing alignment and
transfer spans stay unchanged. Both modes share 2 MiB slab Objects for page-table
pages when space permits; each page is zeroed before publication. Fixed staging
publishes empty directories in batches before writing any leaf, without heap
allocation inside Memory. A capacity refusal before the first directory batch
returns unpublished slabs and restores the cursor; published directories and
their slabs stay pinned for the domain lifetime. Firmware/bootstrap mappings
are inherited unchanged. VER3 entry presence follows the valid/PTE bit and
directory aperture fields. Invalid firmware entries may retain nonzero PCF
bits; those are free slots, while either valid PD0 directory stays reserved.

Heads and drained Snapshot destinations share one pending map and MMU-fence
completion. Mapping tests exercise retained backing through `ObjectMemory::free`
and pool retirement, including release and remapping after the MMU fence.

A placed demand block can keep its original Mapping through relocation.
The Move retains a destination alias; COPY completes before the original VA
is replaced with leaves of the same sizes. Each update and alias retirement
has an MMU fence. ObjectMemory publishes the new tier and releases the old
physical range only after all of them; the Object id and original pin remain.
The unaligned-tail test covers this sequence with delayed MMU completion,
including partial replacement failure and restoration before Move abort.

`demand::Tail` owns its declaration and placed bitmap directly. Faults use the
ordinary `map_part` pin, large-page selection and MMU fence path; replay reads
that PageTables root. Initialized input aliases retain their original source
Mapping through replay and retirement. `map_part` requires the serialized
owner to exclude prior users or hold absent-translation faults for replay.

Fault batches wait for already-posted mapping invalidations, then use one
root-wide replay to cover all flushed PTE writes deferred by MMU backpressure.
They do not retry a separate invalidation for every deferred extent. Mapping
pins stay retained until the real replay fence completes. The burst regression
uses the production MMU and MMIO adapters with emulated BAR completion; it
does not qualify physical GPU latency.
