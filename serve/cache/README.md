# Prefix checkpoints

The exact-token compressed radix index stores complete saved checkpoint positions.
It borrows immutable keys until removal and uses caller-owned node storage, with no
hashes or token-length ceiling. Lookup with `prompt_length - 1` leaves the final
input row to compute when logits were not saved. It does not truncate a recurrent
Flash checkpoint to a shorter common prefix.

This module is metadata only. The provider must bind the model, tokenizer/layout,
adapter version and sharing scope, publish only after its save fence, and hold a
reader through restoration. Flash checkpoint bytes and positional plans live in
`serve/offload`; asynchronous Request restore belongs to `serve/core`. No serving
cache hit, long-context GPU execution or performance result follows from this index.

Focused CPU check: `python3 -m unittest serve.cache.test_prefix_cache`.

The cache wrapper binds exact model/storage generations, tokenizer/layout,
adapter and sharing scope. Save/move operations reserve physical extent bytes;
RAM also includes the exact key allocation, entry metadata and node arena.
Only a terminal fenced save publishes a checkpoint. A pending move retains both
source and destination accounting, hides that candidate and forbids readers;
a fenced failure retains the original extent. An uncertain transfer keeps its
operation and every allocation live. Read leases prevent eviction until restore
retires. The module never submits or manufactures a hardware completion.

The default policy chooses VRAM, then RAM, then NVMe when an extent fits. It
returns unpinned LRU victims for the provider to demote to the next tier, or to
evict at the final tier. Policy does not itself copy bytes or free an Object.
The provider still validates positional lineage and its private writer lease,
submits CE/NVMe operations and emits hit/token-tier receipts only after restore.
Serving integration is pending; these CPU checks prove metadata, not disk I/O.
