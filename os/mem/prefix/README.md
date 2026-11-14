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
must still publish its complete running/main/draft dependency key and fences
through this same owner contract before it can report reuse.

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
current provider retires its checkpoint before model parking or destruction.
Actual GPU SAVE/RESTORE and served-hit qualification remain pending; these
source and CPU checks are not a physical NVMe or three-tier parking result.
