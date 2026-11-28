# Flash prefix cache: running state and positional ownership

The operator requests longest-prefix reuse across VRAM, RAM and NVMe for
agent sessions reaching256K tokens. This work is unfinished. The current
captured Flash Image admits8192KV cells and8192RoPE positions, and the generic
core cache currently has one fixed key with at most1024tokens. Neither is
256K serving support. The latest standard confirmation is360.220513ms and
100.834300tok/s, with the qualification limits in
[full-r2.md](../../experiments/flash-path/full-r2.md). No cache gain is claimed.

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
entire lifetime. Following the 2026-11-14 lane handoff, kv owns Flash checkpoint/cache,
context capture and disk integration; a lane owns the core contract. Proposed extension keeps candidate lookup separate from successful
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

The second component, offload/checkpoint-copy.[ch], now encodes the actual
scatter through the existing Rust DMA encoder. It takes a caller-owned
fenced channel and mapped RAM/VRAM backing, emits bounded1GiB transfers and
one final SYS release, and keeps an owner-polled exact ticket for the batch.
Save has38transfers for the present running layout; restore adds twelve
DEAD-to-pooled mirror writes. Independent following copies may pipeline;
there is no kernel or new FIFO implementation. Disk backing must first be
restored to mapped payload storage by the typed source/Move machinery.

Busy publication retries without changing operands; cancellation drains
already posted data and never publishes a restored bank. Failed polls or
uncertain posts retain the exact ticket. A successful post without a ticket
is quarantined for actual recovery rather than pretending it completed.
Validation covers the complete packed payload, command/release extents,
all running and mirror destinations and CPU staging aliases before writing
staging. Physical aliases, ObjectMemory generation, Image identity and bank
writer leases remain the actual caller's responsibility, not invented IDs
inside the transport helper. Input plan/io are copied at preparation; every
source/destination mapping and persistent command/completion object remains
leased until retirement. Returning1 certifies only this copy, not KV reuse.

The actual C transport plus unmodified Rust DMA/channel modules and exported
FFI functions passes ASan/UBSan CPU transport tests (about0.45s): opaque
payload roundtrip, pooled spare repair and untouched neighboring cells;
whole-batch pending/retirement, busy retry, cancellation, sticky poll failure,
uncertain publication, validation without mutation and4GiB+12B chunking.
The CPU fixture writes the final release itself after copying CPU bytes;
this is no GPU execution or performance evidence. These components remain
outside the serving Image TU. Next comes real Instance ObjectMemory/bank
binding, positional main/draft descriptors and the core async-prefix Op;
no snapshot, skipped token or cache hit is published prematurely.

The original MTP prefill capture now supplies its draft cache descriptor via
tools/offload/prefill_state.py --draft-program mtp-prefill-8. Main descriptors
also retain the actual two KV heads,256dimensions and4-cell page size.
The draft is Q8 with FP16 scales per64values, with a named original FWHT256
key transform before append. Actual retained-program extraction checks all
old main fields unchanged and the draft pointers/transform (about2.52s).
It does not infer allocated cells from RoPE capacity or modify the retained
Image/input assets. The original format/rotation identity must travel with
the loaded Image; matching pointer lengths alone cannot establish it.

offload/checkpoint-position.c plans the main/draft positional Q8 payload from
the actual resident page map. Negative/noninjective mappings cannot name a
private restored bank. Consecutive physical pages coalesce, but packed order
is always logical K,V,Kscale,Vscale then completed pooled rows. Thus save
and restore can have different maps/run counts while their packed offsets
agree. Last partial pages round to the original page granule and remain
privately owned; this does not authorize sharing a mutable partial page.
Only completed indexer rows are positional: running DEAD separately restores
the moving spare, so their destinations do not overlap. Original8192cells
and a CPU permuted-map roundtrip pass (about0.26s); the combined running/KV
roundtrip through original CE packets/channel passes (about0.61s). No GPU
payload or attention arithmetic is executed by these CPU tests.

offload/checkpoint-image.[ch] now checks every live region/mirror with the
actual READY Data Image view resolver, which checks Object namespace and
generation through the existing RAM-owner port. An intrusive parent pin
keeps Objects, VA/MMU maps and source borrows from retiring until the exact
CE copy ticket retires. Poll/cancel errors with live or unknown publication
keep that pin; known pre-post failures unpin. The actual Data Image retirement
plus C/Rust transport CPU test passes (about0.76s), including stale generation,
copied/double pin, failed/pending tickets, then real unmap/lease/free ordering.
This is a parent lifetime pin, not the private bank's write exclusion.
Admission/Step progression must still hold that writer while saving/restoring.
The new optional provider contract in
[provider-prefix-restore.md](provider-prefix-restore.md) will connect that
pending work to core scheduling. Restore candidates, IDs, bank provenance,
owned/accounted backing, tier placement and end-to-end reuse remain next;
none of these components advertises256K or a successful serving cache hit.

## 2026-11-14 implementation and actual GPU failures

The exact-token compressed radix index and tier metadata are published in
`os/mem/prefix` (Rust replacement 79626627). The owner supplies immutable token storage
and a node arena. Only complete saved consumed positions match; lookup retains
the final prompt row without saved logits. Exact Image/storage generations,
tokenizer/layout, adapter and sharing scope are separate identity fields.
Pending saves and moves are invisible, reader leases prevent replacement,
and moves charge both extents until a known completion. RAM budgets include
keys, entry metadata and index storage. Focused ASan/UBSan CPU checks pass,
including 256K keys and 20,000 randomized insert/remove/free operations. None
of this is connected to a serving restore or establishes a cache speedup.

The original source capture at 262144 context/slot-context and four slots
loaded Strata successfully, but failed with engine exit206:
`STRATA_CAPTURE_UNJOURNALED bank=38 offset=217088`. The retained job is
`/workspaces/modelos/jobs/bench-flash-context-capture-r1`. Its outer
`done.json.pass_=true` contradicts the nested source `pass_=false`; the latter
is the actual capture outcome. No 256K source Image or native execution was
delivered. The adapter now preserves its own capture-result.json and propagates
failure to the official parent (24b5337c, 8a32340c); ordinary optional oracles
are unchanged. Source inspection also found that the initialized-state hook
runs in Verify at position zero, while a normal batched prompt first reaches
Verify after prefill. The worker now performs one untimed single-row bootstrap
before the original 128/128 capture request (780a32b6). This repairs the missed
initial boundary; the GPU retry must still establish whether the journal
failure is resolved. Recorder coverage checks were not relaxed.

The fixed low-RAM job
`/workspaces/modelos/jobs/bench-flash-kv-disk24-r1` used exactly24576MiB in
`guest/launcher.json` (the generic memory receipt still labels32768).
Actual Expert RAM allocation was18,585,472,000B. The warmup prompt read
1,767,398,400B for844Experts from disk; the next prompt read606,745,600B for309
Experts before timing out. Its final observation was D=4294967289 (the normal
native-post pending marker for6), C=2 with target6. The official whole job
failed; these partial reads prove exercised transport, not completed offload
serving, TTFT, throughput or output agreement.

Disk epoch retirement previously used a QMD completion even when trailing FE
waits still referred to G0/G1 that the next epoch clears. The disk-only path
now appends an existing ordered SYS timestamp after the chosen endpoint and
all emitted methods, and uses that distinct final cell for its native ticket
(9a3a0fc2, d015be89). Ordinary runs retain their existing endpoint. The actual
CPU command fixture shows that D-only completion cannot retire that disk
epoch; typed-input and diagnostic-tail checks pass. Causality and completed
24GiB serving remain for the single affected retry. All failed raw data stays.

The next serving integration must retain CPU PLE previous-token/slot history,
main/draft consumed positions, positional bank lineage and source writer
exclusion as well as Data Image retirement pins. Prefix NVMe publication also
needs a writable cache backing and real write fences: current input disks and
the existing Expert transport are read-only. Those interfaces are being
coordinated with the launcher and core owners. Agent-trace results remain
unmeasured.

## Architecture landing: versioned checkpoints in Rust

Whole-state per-request ZERO clearing and its idle-reset path are removed.
The initialized version is saved once and restored through the existing
Data Image/CE transport, retaining the real Object/map pin until its fence.
The source classifier's obsolete no_reset field is also deleted.

Checkpoint planning and transfer now share the allocation-free Rust runtime:
serve/gpu-native/src/checkpoint.rs and checkpoint_copy.rs. Their former four
C implementations are deleted. A complete nonzero plan requires running state,
every main QSA paged Q8 pool and the original draft pool. Save and restore use
their actual physical page maps while retaining identical logical offsets;
the moving pooled spare is restored from DEAD. The first CE transfer retains
its drain and independent successors pipeline, with one final SYS release.

Original retained geometry fixtures, a complete main/draft cross-map CPU
roundtrip and the real Data Image/Rust-channel failure/cancellation fixtures
pass. The canonical freestanding runtime object defines all nine checkpoint
exports. These checks establish layout, lifetime and link behavior, without
establishing GPU numerical output, serving prefix reuse or tier roundtrips.
The serving adapter currently restores version0; real Commit history,
nonzero descriptor admission, writable NVMe cache and final reference-output
acceptance remain necessary. No new speed measurements were run.
