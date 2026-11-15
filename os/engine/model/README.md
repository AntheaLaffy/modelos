# Retained model compiler

`Binding::after_activation` admits the Qwen Model, original entries, actual
mappings, charged staging, coherent readback, owned prompt RAM and Channel.
Its unsafe contract requires actual resource initialization/MMU/device fences;
a parsed Image or a completed metadata-only Step is no such proof.

`owner::bind_image_activation` delivers Binding to the SAME registered Image
Instance. It requires the exact completed activation Step ID; rejection returns
Binding for recovery. The unused second-Instance creation wrapper is removed.
`Instance::queue_model_round` supplies typed arguments between Steps; ModelGpu
compiles them with original Models builders and uses the same Step/GpuDevice.

Inputs copies known prompts into charged RAM and retains Request generations.
The immutable Task arena converts scheduler prompt counts into this round's
rows. NativeInputs produces original 0.6B token/causal metadata; VllmInputs uses
the EXISTING 8B paged serializer and exact charged page/sequence/layer records.
Both require dedicated coherent frames with all other writers excluded. No
allocator, transport, serializer fork or owner loop is introduced.

Only nonfinal prompt chunks may return hidden-only results; output sampling
and whole-batch token validation follow the native final fence. Real KV
reservation/initialization/Commit, boot resources and physical device fences
remain necessary. Flash stages are not a whole-forward binding or ready server.

Run `qwen_native_program`, `qwen_program` and `qwen_metadata` Cargo tests via
`os/Cargo.toml`, with CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo.
They exercise existing Image/module ABI and Instance lifecycle. Data/CPU
aliases/MMU/uploads/arithmetic/final device release are CPU-emulated; these
checks do not qualify physical activation, parity or serving.

`commit_kv_for_step`/`abort_kv_for_step` add the same immutable Work and actual
Step status checks to Memory's existing writer/Commit boundary. The new Memory
reservation provider and these functions are CPU-tested; Native begin/retire
adoption and real boot resource production remain unfinished. No Step status
alone proves a provider's physical initialization/visibility contract.
