# Virtio block transport

The existing `BlockQueue` contract covers all negotiated queues of one disk.
Image reads use read-only access. `ModelDisk::bring_up_cache` claims an explicitly
selected writable cache with FLUSH authority through the same initializer,
Objects, rings and direct payload DMA; it does not infer writable space in an
Image. `CacheQueue` separately confines disk addresses to the admitted namespace.

Each ring retains up to42 three-descriptor data requests. Transfers cap physical
slices at4MiB and fill every negotiated ring. Writes reference original pinned
RAM, reads target destination RAM directly, and a two-descriptor FLUSH follows
all data completions across all queues. A foreign completion retains ownership.

Dependencies are `pci::virtio`, original platform RamBuffer pins and the shared
Memory/Step/BlockQueue contracts. No filesystem or second device loop is added.
Run `disk::virtio_blk::` through `os/Cargo.toml` for emulated wire/queue tests;
the canonical build checks privileged initialization. Existing Image read jobs
qualify reads only. Writable cache boot admission and real store/readback are
not qualified yet.
