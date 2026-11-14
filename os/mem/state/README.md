# Versioned model state

The public Rust interface is mod.rs; checkpoint.h and commit.h declare its C
ABI. Private checkpoint.rs owns initialized schema admission, charged metadata
sizing and complete running/main-Q8/draft payload planning. Private commit.rs
owns consumed input position, committed PLE history, epoch and lineage. Its
adjacent tests exercise accepted rows, zero keep, rollback and batch publication.

A plan is byte layout, not a Commit, cache hit or transfer receipt. Publication
follows the actual producing fence; emitted but unconsumed tokens do not advance
position. Positional planning uses authoritative owner-held page maps. Immutable
Image maps describe initialization only. Pending copies retain all backing
owners through their real terminal data and mapping fences.

The runtime currently assembles this module once through the native runtime
crate. It does not also compile another copy under the Core Memory module.
No allocator, channel or GPU module is imported here. The GPU's os/dev/gpu/checkpoint.rs
adapter consumes this interface and owns CE encoding and polling. Its public
CE header is os/dev/gpu/checkpoint.h; os/image/checkpoint.h owns the Image-pin
copy ABI. Existing transport fixtures live under os/dev/gpu/tests. Model Image
binding remains in serve/offload/state-image.h until the provider moves.

Run cargo test --manifest-path serve/gpu-native/Cargo.toml --lib state::tests.
The C ABI and original-source integration fixtures remain beside the provider
bridge in serve/offload: checkpoint-schema-test.py, checkpoint-state-test.py,
checkpoint-position-test.py and state-image-test.py. Those link this actual
module. Transport fixtures test the same module with actual DMA/channel ports.
These are function and lifetime checks, not GPU arithmetic or performance claims.

The Image producer's offload_data.checkpoint_state input can carry the complete
same-source running/main/draft layout from tools/offload/checkpoint_state.py.
The one checkpoint encoder checks source initialization identity, typed GGUF
running geometry, original pool operands, rotary metadata and draft transforms.
It emits the same schema used by initialized-only inputs. The provider binds
all pool descriptors but projects out positional cells for initial restore;
initial page maps are never presented as a live cache receipt.

serve/image/test_checkpoint.py checks source/format/operand rejection.
serve/offload/state-image-test.py also sends a complete schema with nonidentity
maps through the actual Image decoder, C provider header and Memory binder.
The retained256K source uses12main pools and1draft, but source admission and a
plan remain distinct from serving a long prompt or reusing a committed prefix.


The provider calls mos_checkpoint_schema_plan for both initialized and nonzero
versions. Zero uses no live map views and restores running state only. Nonzero
requires a complete current CPU page-map view for each main/draft pool, held
after its actual read/mapping fence and through the copy Op. Views into the
immutable schema are rejected; there is no initial-map fallback. Current maps
may differ from initialization and from the destination's later placement.
The existing canonical planner still owns logical offsets, whole validation,
cross-pool alias rejection and positional payload layout.

Q8 scratch remains private charged staging. Output regions/count/bytes change
only on success; failed binding may change private scratch. The schema binder
remains available to source admission tools, which explicitly inspect initial
maps. Neither this provider API nor a source plan is a mapping fence, Commit,
snapshot publication or cache-hit receipt. checkpoint-schema-test.py exercises
different live physical maps, missing/frozen/duplicate maps, context and extent
failures; state-image-test.py links the production version-zero provider port.


State schema version2 retains the original GPU page_table operand alongside
the relative initial-map payload. Its positional wire record is88bytes;
the bound Q8 record is96bytes, ending in page_table_va. The current decoder
rejects version1 rather than reading old bytes under the new ABI. The source
layout producer emits modelos-checkpoint-layout-v2 and checks this operand
against the same original Program, just like K/V and scale addresses. Older
raw/derived evidence stays available; new schema inputs are regenerated from
the retained source atlas without recording the model again.

mos_checkpoint_map_plan reads only admitted geometry and GPU table operands.
It emits one packed PAGE_TABLE region per main/draft pool without reading a
CPU page map. The existing CE SAVE Op copies those regions to independent
owner-held RAM. Its terminal data/mapping fence permits the resulting LiveMap
views to enter schema_plan; a plan alone does not permit snapshot publication.
The actual CE/channel fixture under os/dev/gpu/tests checks nonidentity main
and draft bytes, pre-fence invisibility and exact-ticket retirement. Source
and schema fixtures check operand mismatch, old-version rejection and complete
validation before any output changes. Physical GPU readback and prefix reuse
still require the provider's actual producing and copy fences.


maps_bind projects the packed completed readback into private Q8 records;
it allows exact in-place rebinding, rejects partial overlap/short or unaligned
RAM, and publishes the Layout only after whole validation. It does not inspect
the table values or invent a fence: the canonical state planner validates the
consumed prefix. Flash activation now uses its existing ImageCopy Job to read
the source tables after the model banks reach READY. Phase24 joins that exact
CE ticket before maps_bind publishes the independent RAM views, then the same
Job saves initialized running state. Initial-only Images have no tables and
post no readback transfer. The RAM Object is charged and retired with that
owner. A later checkpoint must refresh maps at its own bank/mapping fence;
these activation views alone do not establish prefix reuse.


At activation, initial_maps_bind checks the real readback word for word against
the immutable initial page maps, then delegates to maps_bind. A mismatched or
self-aliased readback cannot publish views. Later bank versions use the generic
current-map projection and their own producing/mapping fences; they are not
compared against obsolete initialization values. Flash logs initial_match only
when a nonempty transfer fenced and passed this comparison.

Version.checkpoint admits only a real nonzero owner epoch, valid lineage and
consistent consumed-input history. The CE state transaction freezes that
record and checks it again after both data fences; a changed epoch/history is
a stale source, never a reusable prefix. Position zero has initialized history.

schema_workspace now takes the actual consumed position. Position zero keeps
activation's small running plan; a nonzero prefix reserves one possible run
per used page in each KV/scale plane plus completed pooled rows. It also
returns exact logical payload bytes and full current-table readback bytes.
These map-independent bounds charge only the selected prefix, rather than
allocating staging for the Image's maximum context or trusting initial-map
coalescing. Invalid/out-of-context queries leave the whole output unchanged.
The owner checkpoint_describe port returns its actual fenced Commit and this
footprint between Steps. A provider still allocates and retains all storage,
refreshes maps, validates lineage and waits for the actual StateCopy receipt.

The Flash snapshot provider uses a per-version frame layout from the same
footprint: Q8/Regions, complete current-map RAM, CE descriptors/commands and
release, then the logical payload, all in one charged mapped RAM Object.
Region metadata covers every possible prefix run. CE descriptor/command
capacity covers mirrors and 1GiB chunks up to the existing 21-bit native packet
limit; the actual coalesced plan must fit that packet. Maximum-context budget
queries therefore keep all Q8/Region metadata without rejecting activation for
an unobserved worst-case fragment count. Multiple-packet copies remain future
work; this does not claim arbitrary fragmentation fits a single post. Binding requires a real
completed mapping and creates no Commit or cache receipt. The provider saves
only the unchanged described bank version, then waits for both StateCopy
fences. Retirement waits for every copy user and the real unmap fence. This
provides snapshot backing; a radix publication and served hit remain separate.

A parked snapshot retains exact immutable schema bytes in the charged frame
prefix before Q8/Regions. Its logical Instance identity stays stable while
the physical backend is retired. Resume compares the new admitted schema
byte for byte before posting any remap, then rebinds CE/readback/payload
addresses after that actual mapping fence. The saved Commit and payload stay
unchanged; reactivation itself neither restores state nor reports a hit.


`Bank` borrows the admitted Image's original range rows, with a separate
source and destination address for every slot/range. StateCopy projects both
actual page-table reads and every payload/mirror span through that view.
All spans validate before the Region batch changes; an uncovered tail never
falls back to an unprojected address. The existing ImageCopy then checks and
pins the selected Data Image's actual Object generations. CPU fixtures save
and restore full main/draft state between distinct bank Objects and different
page maps, without touching the canonical or source bank.

The shared `abi.rs` contains value definitions only. It introduces no second
codec or runtime. `os/dev/gpu/state_owner.rs` now owns channel acquisition,
Copy start/poll, both fences and Version publication. The former C phase loop
is deleted; model adapters supply operand views and state notification. Busy
admission, stale source, invalid publication and unknown completion retain the
owner. Tests link the actual C adapters to that same Rust owner and native
encoder/ImageCopy, including initialization and unchanged saved versions.
The remaining Snapshot provider phase loop in model.c is the next cleanup.
Explicit Core reuse across concurrent slots remains unfinished: canonical
slot0 aliases may be rebound, so admission must first verify each actual
mapping's Object generation rather than trusting a slot number.
