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

`PagedInputLayout::capacity` sizes the same existing paged serializer's retained
wire and CPU preparation records from the admitted Image envelope. One
`PagedInputs::after_mapping_capacity` can prepare successive idle-owner shapes;
each round still uses the original Shape policy and exact serializer offsets.
Its private tail holds immutable scale-one and reset-zero operands. Explicit
fixed-shape bindings keep their original no-write constructor contract.
Run qwen_program's actual_image_prefill128 and actual_image_decode1 cases.
They inspect actual serialized IDs/positions/page slots and preserve unchanged
rejected frames; device math, aliases and fences remain CPU-emulated. `paged_rounds::ExecutionLayout` now supplies the paged argument frame and
scratch requirements to the same Image activation. Its live argument provider
chooses the original single-Request prefill/continuation/decode shape from Work,
and the same compiler/serializer/Step publishes its canonical Commit. The
`actual_image_automatic_prefill128_decode1` CPU case exercises both publications
without queued captured rounds. Multi-Request automatic composition and actual
8B serving remain pending.

The OS `model::runtime::Runtime` port replaces the architecture enum at the
Engine boundary. `RuntimeSlot` retains the original binding or loaded compiler
and device in the same charged argument frame. Its OS Binding is an exclusive
borrow; admission refusal returns that same storage and all device owners.
Native and paged argument layouts include the exact slot size/alignment, with
no extra allocation or compiled model capacity. The original per-round Work,
Version and complete Step boundaries remain unchanged. `Round::borrowed`
provides typed immutable arguments; a foreign schema is refused without
reading it or changing the loaded compiler. This interface change has CPU
contract coverage only until a new actual artifact is qualified.
