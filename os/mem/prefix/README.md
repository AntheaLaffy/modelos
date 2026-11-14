# Prefix checkpoints

The allocation-free Rust implementation is `mod.rs`; the C headers expose
the same owner ABI. The compressed radix index borrows complete immutable token
keys and caller-owned node storage. It has no token-length ceiling and never
slices a recurrent checkpoint to a shorter common prefix.

A dependency key and its consumed main input position are separate. MTP draft
state can depend on the next token beyond the main Commit. For a saved main
position n, that state needs a key through token n. Lookup compares the entire
dependency key and restores only a positive consumed position below the prompt
length, leaving a main input row to compute without cached logits. An exact
prompt-key match can therefore reuse n = prompt_length - 1. A different lookahead
token invalidates that candidate even when the main consumed tokens match.

The cache binds exact model/storage generations, tokenizer/layout, adapter and
sharing scope. Save reserves physical extent accounting; RAM also includes the
immutable key allocation, entry metadata and node arena. Only a terminal save
fence publishes a candidate. Reader leases protect it through restoration.

A Move is a whole batch. Preflight checks every entry, reader lease, destination,
aggregate tier budget and epoch before changing any entry. Both extents remain
accounted and all moving candidates are hidden until the common data and mapping
fence. A fenced failure rolls the entire batch back; uncertain completion retains
the active Op and both backings. There is no per-entry early publication.

The default policy selects VRAM, then RAM, then NVMe when an extent fits and
returns unpinned LRU victims for demotion or final-tier eviction. The provider
owns real Objects, writer leases and existing CE/NVMe Ops; metadata never copies
bytes, allocates a second transport or manufactures a hardware completion.

Focused CPU check: `python3 -m unittest discover -s os/mem/prefix -p test_prefix_cache.py`. Actual
Rust is linked into the C fixtures, which cover exact 256K keys, randomized key
lifetimes, MTP dependency matching, identities, read leases and atomic batched
Move publication. These prove metadata contracts, not serving cache hits or
physical disk I/O. Request restoration belongs to `serve/core`; Flash state
plans and transfer leases live in `serve/gpu-native` and `serve/offload`.

The Native block provider now uses this exact-token index for its one retained
checkpoint. It owns the key in its charged cache Request metadata Object and
shares immutable physical blocks through its existing reference counts.
Removing a lookup does not drop older readers' block references. Parking hides
the lookup before freeing its physical prefix. Core no longer stores a second
inline key or runs a second match/fallback path. Flash's full state provider
publishes its complete running/main/draft dependency key after the actual CE
save and restores it through this same owner contract.

`snapshot.rs` supplies the owner for one retained complete provider snapshot.
It allocates charged metadata and an immutable token Object, uses this same
radix and lease/accounting implementation, and polls the provider's existing
save/restore/retire ports. No candidate is published before the full save
fence; a restore receipt carries an exact ticket, consumed position and RAM
tier only after all restore fences. Scope/lookahead mismatches miss; unknown
restore errors retain the reader and all backing. Replacing a checkpoint
waits for the previous mapping's retirement before freeing its key.
This module is storage ownership, not an additional cache or byte transport.
The Flash serving adapter now calls it between the batched prefill fence
(main consumed n, dependency key n+1) and the first emitting window. Core's
restore receipt carries the actual consumed position and RAM tier; the owner
skips version-zero restoration and computes the remaining prompt suffix.
A pending exclusive-bank restore holds every Step writer, while independent
providers retain their existing concurrency. Cancellation drains the restore
and Core suppresses a serving hit after cancellation. The RAM envelope is
reserved in the Instance bounds before admission. Multi-slot snapshot views
are not implemented; those candidates miss before any copy is accepted. The
provider suspends its mapping before model parking, retaining the same RAM
Object, immutable key and committed version. The logical Instance identity
outlives the physical backend. A retained exact state schema occupies the
frame's charged prefix; reactivation compares those bytes before remapping
and rebinds every GPU address after its real mapping fence. Destruction still
retires the complete checkpoint. No old Image pointer is needed while parked.

Actual function evidence: `kv-prefix-state-witness-r2` saves/restores149317680
bytes at consumed2047/dependencies2048, then completes both2048/1 requests
with reference token332/text**. This is a RAM prefix hit in one activation.
Across-park GPU qualification is the separate committed
`witness-flash-prefix-park-ram` case; its CPU owner/schema/remap checks passed.
Neither case claims physical NVMe or complete three-tier parking.

Per-Instance control snapshots expose Core's fenced hit/skipped counters by
physical source tier and provider publications completed inside a producing
Step. A parked RAM checkpoint does not create another publication or hit;
pending/cancelled restores do not enter the serving counters.


Provider snapshots can park the same radix entry in an explicitly admitted
Disk tier. The existing MoveOp hides it and charges both backings until the
provider's unmap/write/flush fence. Rebind charges RAM alongside Disk, reads
back the same Object, checks its retained immutable schema, and remaps it
before publishing the RAM candidate. Model pointers are detached only after
parking; the key, Commit and logical Instance identity remain unchanged.
The first restore after materialization reports Disk as its origin; subsequent
resident restores report RAM. Moving and reactivating do not increment the
publication count. CPU tests cover these contracts; actual served Disk reuse
requires the disk parking witness's data fences, outputs and tier counters.

`provider.rs` is the full-state provider behind that same opaque descriptor.
Memory owns its save/restore, immutable schema copy, suspend/resume and retire
phases in Rust. The descriptor includes the Native checkpoint's opaque storage
in the original charged prefix allocation. Model callbacks borrow admitted
fields and bind the original Native Frame/StateCopy; they contain no provider
phase loop. The provider compares the actual Commit after mapping, publishes
only after the complete Native copy fence, and retains accepted errors.
Parking preserves the same Mapped Object and uses its existing Move/flush
ports. Resume verifies schema before a fresh mapping; Native frame operands
are rebound before the next actual restore post. No old Image pointer is
dereferenced while parked, and no separate codec, cache or transport exists.

`python3 serve/offload/checkpoint-parking-test.py` compiles the actual C model
adapters with this Rust provider and the original mapping/schema/frame code.
It covers stale Commit, busy admission, no early publication, immutable saved
Version, schema mismatch before remap, new fenced VA, pending ownership and
RAM/Disk roundtrips. Its RAM/MMU/copy/Disk completions are emulated; serving
and physical device claims require the corresponding actual guest receipt.
