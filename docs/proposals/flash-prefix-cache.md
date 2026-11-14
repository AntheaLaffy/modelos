# Flash prefix cache: running state and positional ownership

The operator requests longest-prefix reuse across VRAM, RAM and NVMe for
agent sessions reaching256K tokens. This work is unfinished. The current
captured Flash Image admits8192KV cells and8192RoPE positions, and the generic
core cache currently has one fixed key with at most1024tokens. Neither is
256K serving support. The current standard floor remains435.903418ms and
101.363826tok/s; no new cache or GPU result is claimed here.

Strata0.1.45.3 separates two kinds of state. Its generate.cpp1770–1810 and
core/conversation_state.cpp107–215 save running GDN recurrence/convolution,
PLE normalized history, indexer raw tail/dead row/block position. Positional
QSA K/V, scales, pooled index keys and draft KV remain immutable below the
checkpoint only while those cells still belong to the same token lineage.
A reset or another sequence overwriting the arena invalidates that proof.
Its full conversation_snapshot.cpp explicitly saves positional payloads
when parking a conversation; a running checkpoint alone is insufficient.

The captured Image's running payload is118,063,152B in38regions:36GDN layers
at3,268,608B (117,669,888B total), nine PLE history rows at10240floats
(368,640B), and12indexers each with1536B tail,512B dead row and4B block
position (24,624B total). These typed extents come from the original kernel
arguments/admitted geometry. The464,517,508B reset's ZERO spans are
compression extents, not token-major state geometry. They are not reused as
checkpoint layout. The PLE convolution weights are immutable and excluded.

Restore also reconstructs indexer pooled[tokens/4] from the saved dead row.
Strata performs that extra copy after restoring each dead row; omitting it
makes an earlier checkpoint use the later sequence's moving pooled spare.
New offload/checkpoint-plan.[ch] describes these exact running regions and
restore mirrors without issuing work. It validates all extents and output
capacity/aliasing before writing any output; it does not allocate objects,
prove a prefix hit or participate in serving yet. The queued disk/full GPU
chain's behavior is unaffected by these unused files.

The next mechanism binds each plan to a real Instance/ObjectMemory generation
and sequence-bank lease, allocates caller-owned snapshot storage, then
executes batched CE save/restore with exact tickets before publishing metadata.
Every snapshot needs exact token IDs, position, PLE previous-token state,
Image/precision identity and positional provenance. It cannot be advertised
as reusable until running-state and positional fences both complete. RAM or
disk backing must remain owned while a restore is pending. No source hash or
new GPU code is needed: original-copy methods and exact token comparison
suffice. This plan adds no cache admission policy or fixed safety gate.

Generic core/native coordination is needed for variable-length longest-prefix
lookup and restoring a private Flash bank without a simultaneous writer.
The current fixed single-key Publish/Restore interface cannot represent that
entire lifetime. DMA owns the Flash state/movement side; Codex owns the core
contract. Proposed extension keeps candidate lookup separate from successful
activation/restore and counts skipped tokens only after a fenced restoration.
No borrowed descriptor pointer outlives the admitted Image. A later allocation
phase must expand actual KV/page-table/RoPE capacity and three-tier backing;
changing a max-context label or accepting a256K key does not implement it.

After496a4e86, actual planner tests pass with ASan/UBSan using the retained
prefill-state.json and canonical admitted geometry. They confirm38regions/
118,063,152B,8192bound/8193rejection, exact opaque-state roundtrip and pooled
spare repair, and unchanged outputs on insufficient capacity, overflow,
source overlap, zero row capacity or output/input aliasing. The test copies
only CPU fixture storage; it executes no GPU arithmetic or serving cache hit.
No runtime Image TU is changed by this unused first component.

Integration must also distinguish consumed input position from the last
emitted sample. Flash normally conditions on prompt_count-1 rows, then feeds
the final prompt token through the first verifying window. A checkpoint key
must describe exactly committed/consumed IDs, not blindly all HTTP prompt
tokens or the sampled next token. Main and draft positions need explicit
receipts. The current prefill-state manifest covers12main QSA layers, not
the draft KV; that missing positional descriptor must be supplied from the
original draft Program before a complete cached restore is published.
