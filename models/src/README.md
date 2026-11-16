# Runtime model adapters

`activation::FACTORY` constructs the selected model in Image-owned charged
storage. Qwen3 has one native forward and parameter path for both 0.6B and
8B; Flash owns its own recurrence, state schema and Expert composition.

The public interface is that factory and the model Program builders. The
executable passes the factory to the OS entry. Models implement the OS model
activation/runtime traits; Image owns resource allocation and fences, and
the original Instance owns scheduling, admission and Commit.

Dependencies are the OS Image, Memory and GPU/Program contracts. Models add
no allocator, device transport or execution loop. Full Flash serving and
shared-prefix/tier behavior retain their separately recorded boundaries.

Run `qwen_native_program` and affected Flash/Program targets via
`models/Cargo.toml`, with the canonical Cargo target. CPU fixtures emulate
device math/fences. Real guest records qualify only their actual artifacts;
see `docs/reports/native-request.md` for the two model sizes.
