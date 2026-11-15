# Qwen3 architecture

`Model::bind` validates named tensors, geometry and original Programs from the
selected Native Image. Both 0.6B and 8B numerical variants use the same Image
binding and GPU recorder. Dimensions and serving bounds come from the Image;
original binaries still impose their admitted shape specializations.

`Model::compile_native`, `compile_greedy` and `compile_forward` are the public
Program builders. They retain actual code/function/operand Mapping owners and
private staging. A builder emits one linked compute/copy Program; it neither
posts work nor owns another scheduler, allocator or Commit loop.
`os/engine/model` binds these builders to the existing Instance and GpuDevice.
Its submit path compiles current normalized Work, then the same Step posts and
polls the Channel. An Image envelope alone initializes no GPU resources.

`producer.py` packs checkpoint tensors and their declared envelope. It shares
strict metadata IO with the current Image tool; consolidating the remaining
`serve/image` tooling is unfinished. Weights stay outside this checkout.

Run `CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo cargo test
--manifest-path os/Cargo.toml --test qwen_native_program --test qwen_program`.
The tests use current model Images and complete original modules, including
relocations. CPU aliases, uploads, MMU fences, arithmetic and native releases
are emulated. They qualify the Rust mechanism and ABI, not physical activation,
new serving outputs or parity. Per-round known inputs now come from owned
prompts and Memory KV reservations through the existing native/paged serializers.
Native admission now calls the same Memory pool and final Step publishes one
canonical Commit of consumed inputs. Physical pool initialization and the boot
caller supplying actual resources/Binding remain unfinished.

`program::activation::Modules` derives the complete original module footprint,
resolves callable-only dependencies through their actual reserved code mappings,
relocates with the one Cubin loader and encodes one original CAB5 upload batch.
The same Engine Step/GpuDevice supplies its completion; only its exact completed
GPU node unlocks kernel/function binding. This composes no forward computation
and allocates or polls nothing. CPU fixtures emulate device completion, not the
physical code upload or boot activation.
