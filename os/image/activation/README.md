# Image activation owner

`Activation::open` owns one selected Native Image's original reader and checked
metadata. `take_parts` transfers that same reader exactly once. Body, Upload,
Code, Resources and Acceptance retain the same Image/Instance identity through
original disk, MMU and whole GPU initialization fences. A failed owner remains
retained; dropping a stage never grants release or reset.

Acceptance hands the original compiler/channel to the same registered Instance
through `bind_image_activation`. That final fence/identity check is a lifecycle
handoff, not another loader. Normal scheduler Work builds each later Program.
The selected tokenizer binds from the sealed original System payload.

Dependencies are original Memory, Space/MMU, Channels, Step, the Image-selected
`models::activation::Model` and immutable Image views. The common stages know
no architecture names or Forward ABI. They use model ports for checked schema,
state requirements, argument records, serializer and compiler binding. Engine
accepts the `models::runtime` port and retains its same original device owner;
there is no private transport, allocator, copied Image or second owner loop.

Use the kernel-feature compile and scoped native/Graph load tests. The retained
`native-model-r10` receipt qualifies the pre-relocation0.6B case only; no healthy
GPU request is repeated for this module move.

The same inherited Channel carries live static-GR compute geometry through
all stage handoffs and refusals. Acceptance requires it for the original
attention/linear recipes; a missing reply has no guessed hardware fallback.

Code uses the Image-owned original module upload and registry. Model selection
comes from the checked Image ABI/backend and tensor contract. The native
resource ports admit the original native causal backend and paged Qwen inputs,
including model-requested page granularity, scratch and live round arguments.
The paged automatic port currently covers one Request. Catalogue continuation retains each completed source. Full Graph/Flash
execution remains subsequent work; no unsupported source becomes metadata-only
Ready.

The same stage pipeline now walks supported Native sources in catalogue order.
`catalogue::Retained` charges one table for their original completed owners;
source readers, payloads, mappings and compiler inputs remain pinned when the
next source starts. Unsupported Graph execution stays unbound. Fresh exclusive
VA leases have no accepted users in their affected range; existing mappings
are not replaced using an old bootstrap fence.

`image::loading::StagingRanges` splits opaque weights by the hardware leaf span
so a large model needs no single contiguous RAM staging Object. Body reads each
piece through its existing Move/Step. Upload validates full coverage and copies
all pieces to one complete GPU tensor extent in its existing whole CE Step.
Parsed Programs keep their whole CPU view. All pieces currently remain retained;
this is bounded per Object, not a constant total-RAM streaming claim.

The `boot_memory` source/staging case checks actual Native headers, fragmented
RAM admission and exact logical coverage. Its canonical-system case (with
MODELOS_SYSTEM_IMAGE) checks both current Native sources and repeated cursor
exhaustion. The actual owner/device path still needs a new guest receipt.
