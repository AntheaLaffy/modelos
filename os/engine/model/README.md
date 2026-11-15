# Retained model compiler

`Binding::after_activation` admits the selected Qwen Model, original entries,
actual mappings, charged staging, coherent token readback, owned prompt RAM and
Channel. Its unsafe contract requires actual initialization/MMU/device fences
and exact CPU aliases; a completed metadata-only Step is no such proof.

`owner::bind_image_activation` delivers the fenced Binding to the SAME Instance
that boot registered from its Image. It requires the exact completed activation
Step ID; failure returns Binding for recovery without publishing readiness.
The unused second-Instance creation wrapper is removed.
`Instance::queue_model_round` supplies typed current-round arguments between
Steps. `ModelGpu` compiles them with the original Models builders at submit,
then posts and polls the same Step/GpuDevice. No callback, precompiled shape,
second transport or owner loop is installed.

`Inputs` copies admission's known prompt into caller-charged RAM. Request
identity/generation and accepted readers prevent premature reuse. Scheduler
Work.count is the full prompt length; the immutable posted Work arena converts
it to min(quantum, remaining prompt), or one decode row. Hidden-only products
are admitted only for nonfinal prompt chunks, so no output event is invented.
The final native fence precedes whole-batch token validation and publication.
Both input adapters require a dedicated, disjoint coherent frame; the unsafe
provider must exclude every other writer, not merely another metadata producer.

NativeInputs now writes original 0.6B token/position/causal metadata from the
reserve-owned prompts and existing Memory KV reservations before compilation.
It uses the same coherent mapped RAM and sampler counter-reset source; no
upload loop or second allocator is introduced. VllmInputs now adapts the same
Memory slot reservations and owned prompts to the existing 8B paged serializer,
then binds every original layer's metadata views in this one charged frame.
Real Memory KV reservation/initialization, boot inputs and physical fences
remain necessary; these unsafe data ports do not supply those proofs.
Flash's stage compilers are not a complete forward and cannot masquerade as a
whole-model binding. Physical activation, boot adoption and serving are pending.

Run the existing `qwen_native_program` and `qwen_program` Cargo tests through
`os/Cargo.toml`, with CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo. They
exercise actual Instance admission/scheduling/events/acknowledgement/retirement
and original module ABI with CPU-emulated device data, math and fences.
