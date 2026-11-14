# Model Image

NativeHeader validates the selected disk's header and capacity before live
allocation. Its directory range is read by the Engine's activation Step.
NativeDirectory borrows the checked immutable bytes and exposes named Tensor
and original Program sources. NativeHeader::bind validates those bytes against
the same header; it neither substitutes a catalogue nor embeds a model shape.

ActivationPlan supplies weight, rotary and module ranges. The Engine owns
submission, completion, cancellation and initial state publication. Image has
no separate activation owner or polling loop.

NativeBinding borrows an Instance's retained fenced MappingView records. It
resolves tensors over physical parts only when their actual GPU aliases are
continuous. A Move or unmap must end that borrow before replacing the mapping.
The caller retains the Object generation and mapping tickets until its final
Step drains; constructing a view does not acquire or fence device resources.
Qwen3 tensor names, layer shapes and architecture semantics live in models/.

The graph directory, graph binding and initialized-data loader still contain
legacy raw-pointer adapters; their replacement is pending. The direct Native
interface does not use those adapters. Runtime compilation and GPU first use
of the new Rust path are pending; previous C-runtime results do not qualify it.

Cross-module checks are tests/native_image.rs and tests/test_native_descriptor.py.
They read only the header/directory of the current sole model Images, with CPU
mapping fixtures. They claim admission and address checking, not GPU execution.
