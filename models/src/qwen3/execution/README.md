# Qwen3 execution adapter

`Binding::after_activation` admits original code/tensors, fenced mappings,
charged commands, coherent readback, private prompts/KV and the real Channel.
The OS Image owner delivers its runtime borrow to the same registered Instance.
Refusals retain the original Channel or constructed Binding.

The public port implements OS `model::runtime::Runtime`. `RuntimeSlot` retains
that binding or loaded compiler/device in the original charged argument frame.
`NativeRounds` and `PagedRounds` serialize live immutable Work using owned
prompts, Version and actual KV assignments. Both lower the common Qwen Op
composer with their original parameter ABIs. Explicit producers use the same
compiler; a foreign argument schema is refused before payload access.

Dependencies are admitted Image facts and the OS GPU/Program, Memory and Step
interfaces. Only the existing Step/GpuDevice posts; readback is checked before
canonical whole-batch Commit of consumed inputs. Cancellation drains writers
without advancing Version. No allocator, transport or second loop lives here.

Run `qwen_native_program` and `qwen_program` via `models/Cargo.toml` and the
canonical Cargo target. CPU fixtures emulate device math/fences. The retained
shared-composer pair is exact for the two original 0.6B cases; the later 8B
case completes but fails strict comparison. Those receipts precede the new
factory/crate port, whose real guest first use remains pending.
