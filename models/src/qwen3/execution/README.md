# Qwen3 execution adapter

`Binding::after_activation` admits the selected Image's original code/tensors,
fenced mappings, charged commands, coherent output, private prompts/KV and
the real Channel. Its runtime is retained in the same Image-owned frame.

`RuntimeSlot` implements the OS model runtime port. `NativeRounds` serializes
live immutable Work, consumed-input Version and actual KV assignments for
both 0.6B and 8B. One forward/compiler serves explicit and automatic rounds.
The existing Step/GpuDevice posts; whole-Step drainage precedes canonical
Commit and readback. Cancellation drains without publishing state.

Dependencies are the OS Image, GPU/Program, Memory and Step interfaces. No
allocator, transport or second execution loop lives here. Run the two Image
factory cases in `qwen_native_program` through `models/Cargo.toml` and the
canonical Cargo target; these CPU fixtures emulate arithmetic/releases.
Actual guest evidence and comparison numbers are in `docs/reports/native-request.md`.
