# Qwen3 execution adapter

`Binding::after_activation` admits the selected Image's original code/tensors,
fenced mappings, charged commands, coherent output, private prompts/KV and
the real Channel. Its runtime is retained in the same Image-owned frame.

`RuntimeSlot` implements the OS model runtime port. `NativeRounds` serializes
live immutable Work, consumed-input Version and actual KV assignments for
both 0.6B and 8B. One forward/compiler serves explicit and automatic rounds.
NativeAcceptance retains a separate VRAM command Object and its coherent
source in the same Memory/Space owner. The Program's CAB5 prefix copies the
used CB0/QMD bytes and acquires its device release before compute; there is
one host submission and the original final fence. The dedicated sampler counters are prepared before compute; contiguous
final rows are head-input views. Decode therefore uses one dependent compute
root, retaining gathers for strided prefill selections. Preparation still rebuilds
the plan each round; this is not a persistent-plan or timing qualification.
The existing Step/GpuDevice posts; whole-Step drainage precedes canonical
Commit and readback. Cancellation drains without publishing state.

Dependencies are the OS Image, GPU/Program, Memory and Step interfaces. No
allocator, transport or second execution loop lives here. Run the two Image
factory cases in `qwen_native_program` through `models/Cargo.toml` and the
canonical Cargo target; these CPU fixtures emulate arithmetic/releases.
Actual guest evidence and comparison numbers are in `docs/reports/native-request.md`.
