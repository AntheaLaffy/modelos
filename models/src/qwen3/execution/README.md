# Qwen3 execution adapter

`Binding::after_activation` binds the Image's fenced code/tensors, charged
commands, coherent output, prompts/KV and actual Channel. `RuntimeSlot`
implements the OS model port in the existing charged Image frame.

`NativeRounds` prepares fresh Work/causal metadata and KV assignments for both
Images. One compiler builds the forward from original operator factories.
Its last drained decode encoding stays beside the same storage; exact config
and resource identities permit reuse. It retains no old Work or Version.
Changing shape/phase discards the encoding. Each Step validates current Work,
owns its KV writers and drains before canonical Commit/readback; cancellation
aborts publication. There is no second scheduler or execution loop.

NativeAcceptance charges VRAM descriptors and a separate coherent CPU source
through Memory/Space. One CAB5 prefix and device acquire restore descriptors
before the dependent compute root; GPU descriptor immutability is not assumed.
Dedicated sampler preparation precedes compute. Contiguous final rows are
head-input views; strided prefill retains its original gather. Causal inputs
remain coherent RAM, and descriptors are still transferred each Step.

Dependencies are the OS Image, GPU/Program, Memory and Step traits. Run
`qwen3`, `qwen_metadata` and `qwen_native_program` via `models/Cargo.toml` in
the canonical Cargo target. CPU fixtures emulate math/MMU/releases. Actual
guest receipts and reference observations are in
`docs/reports/native-request.md`; CPU checks supply no timing qualification.
