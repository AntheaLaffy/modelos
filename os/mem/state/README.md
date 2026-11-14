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
No allocator, channel or GPU module is imported here. The GPU's checkpoint_copy
adapter consumes this interface and owns CE encoding and polling. Model Image
binding remains in serve/offload/state-image.h until the provider moves.

Run cargo test --manifest-path serve/gpu-native/Cargo.toml --lib state::tests.
The C ABI and original-source integration fixtures remain beside the provider
bridge in serve/offload: checkpoint-schema-test.py, checkpoint-state-test.py,
checkpoint-position-test.py and state-image-test.py. Those link this actual
module. Transport fixtures test the same module with actual DMA/channel ports.
These are function and lifetime checks, not GPU arithmetic or performance claims.
