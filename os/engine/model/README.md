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

Inputs uses one exact charged arena for known prompts, non-Copy Memory KV
reservations, assignment views and Commit scratch. Admission calls the same
Memory pool; the external integer-slot ownership constructor is removed.
The immutable Task arena converts scheduler prompt counts into this round's
rows. NativeInputs produces original 0.6B token/causal metadata; VllmInputs uses
the EXISTING 8B paged serializer and exact charged page/sequence/layer records.
Both require dedicated coherent frames with all other writers excluded. No
allocator, transport, serializer fork or owner loop is introduced.

Only nonfinal prompt chunks may return hidden-only results. After full Program
validation, one pending writer is registered per Request. After the same native
Step drains, all readback tokens are checked before one canonical whole-batch
Commit of consumed known inputs. Invalid results or cancellation abort those
writers without advancing Version. Sampled outputs never become Commit inputs.
Actual pool initialization, copied-prefix restore and MMU/visibility fences
remain unsafe provider obligations; boot resource production is unfinished.
Flash stages are not a whole-forward binding or ready server.

Run `qwen_native_program`, `qwen_program` and `qwen_metadata` Cargo tests via
`os/Cargo.toml`, with CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo.
They exercise existing Image/module ABI and Instance lifecycle. Data/CPU
aliases/MMU/uploads/arithmetic/final device release are CPU-emulated; these
checks do not qualify physical activation, parity or serving.

`commit_kv_for_step`/`abort_kv_for_step` add the same immutable Work and actual
Step status checks to Memory's existing writer/Commit boundary. The new Memory
reservation provider is now called by Native admission/begin/retire. Scoped CPU
fixtures emulate initialization and device completion; real boot resource
production remains unfinished. No Step status
alone proves a provider's physical initialization/visibility contract.
