# Qwen3 execution adapter

`Binding::after_activation` admits original code/tensors, real mappings,
charged command storage, coherent readback, private prompts/KV and Channel.
`owner::bind_image_activation` delivers it to the same registered Instance
using the exact completed activation Step. Refused Bindings remain owned.

`NativeRounds` supplies live argument data when the original Native owner
prepares normalized immutable Work. Its external charged Forward/layer/last-row
records are reused only after the current Program drains. Models constructs
the Forward; NativeInputs serializes the owned prompt, Version and actual KV
assignments. Explicit queued rounds use the same compiler for other producers.
There is no second allocator, transport, input codec or execution loop.

Only the original Step/GpuDevice path posts the compiled Program. All sampled
readbacks are checked before one canonical Commit of consumed known inputs.
Cancellation drains and aborts writers without advancing Version. Slot/command
reuse requires that complete boundary; sampled output is not a Commit input.

Run `qwen_native_program`'s single-request128 Cargo case via `os/Cargo.toml`
with the canonical Cargo target. It exercises actual Instance admission,
automatic prefill→decode, prompt ownership and metadata, with emulated device
math/fences. Actual guest `native-acceptance-r1` qualifies resource binding;
the pre-move `native-model-r10` receipt qualifies one exact original 128/128
GPU request. The CPU case is not a second physical qualification.

`activation::StateLayout` and `ExecutionLayout` are the model's requirement
and argument ports for that same Image activation. Image allocates the charged
CPU frame and device extents; `initialize` binds original tensors and bounded
K/V views there. The model owns Layer/Forward ABI offsets and the live scratch
recipe. `Arguments::rounds` attaches the same NativeRounds without another
allocator, mapping, upload, submission or lifecycle owner. The automatic native
CPU case also checks refused short frames/KV and the initialized operands.
