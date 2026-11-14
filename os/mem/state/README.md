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
