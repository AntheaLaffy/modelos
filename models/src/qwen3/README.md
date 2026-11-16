# Qwen3 model builders

The adapter binds the admitted Native Image's tensor geometry and original
Programs. One `forward::compose` transformer Op order drives both Image-sized native
kernel lowerings. Original matrix candidates are selected by Op and shape;
original entries, parameter ABIs and reduction recipes are retained.

The public interface is `Model`, the `native`/`program` builders, and
`execution::Binding`. The activation factory implements the OS model trait and
retains private serializers/arguments in the same charged Image context.

Dependencies are `modelos_core::{image, gpu, memory, model}` and its Step
contract. The OS owns Image allocation/fences and Instance scheduling. All
code, operands, scratch and commands remain retained through accepted work,
cancellation drainage or reset. There is no architecture-specific device loop.

Run `qwen3`, `qwen_native_program` and `qwen_program` via `models/Cargo.toml`
with the canonical Cargo target. CPU cases use emulated math/MMU/fences. Two
original 0.6B cases are exact on the retained shared-composer artifact. The
later 8B case completes with a strict mismatch; it is reported beside the
original vLLM self-spread. New factory/crate first use remains pending.
