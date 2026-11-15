# Retained model compiler

`Binding::after_activation` admits the selected Qwen Model, original entries,
actual mappings, charged staging, coherent token readback, owned prompt RAM and
Channel. Its unsafe contract requires actual initialization/MMU/device fences
and exact CPU aliases; a completed metadata-only Step is no such proof.

`owner::create_from_binding` registers that binding in the existing registry.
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

The public queue port still requires a real producer of initialized token,
position and KV metadata. It does not produce those inputs automatically.
Flash's stage compilers are not a complete forward and cannot masquerade as a
whole-model binding. Physical activation, boot adoption and serving are pending.

Run the existing `qwen_native_program` and `qwen_program` Cargo tests through
`os/Cargo.toml`, with CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo. They
exercise actual Instance admission/scheduling/events/acknowledgement/retirement
and original module ABI with CPU-emulated device data, math and fences.
