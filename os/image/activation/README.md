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

Dependencies are original Memory, Space/MMU, Channels, Step, model builders and
immutable Image views. No private transport, allocator, copied Image or second
owner loop lives here. The direct Qwen adaptation dependency is a remaining
interface cleanup, not a claim that all model formats are already activated.

Use the kernel-feature compile and scoped native/Graph load tests. The retained
`native-model-r10` receipt qualifies the pre-relocation0.6B case only; no healthy
GPU request is repeated for this module move.

The same inherited Channel carries live static-GR compute geometry through
all stage handoffs and refusals. Acceptance requires it for the original
attention/linear recipes; a missing reply has no guessed hardware fallback.

Code uses the Image-owned original module upload and registry, without a
Qwen Program uploader. Its selected tensor binding and Resources/Forward ports
still depend directly on Qwen; the model-interface cleanup remains open.

Qwen's state sizes and CPU argument records now come from its model activation
port. Acceptance reserves one opaque charged frame and the requested staging
and scratch extents. It does not lay out Layer or Forward records or construct
per-layer tensor operands. Image keeps the actual Mapping/Step/channel owners;
the direct model selection and input/binding interfaces still need separation.
