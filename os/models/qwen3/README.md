# Qwen3 model builders

## What it is

The Qwen3 adapter: binds the admitted Native Image's tensors, dimensions and
original Programs, and supplies live arguments to the shared GPU recorder.

`Model` binds the admitted Native Image's tensors, dimensions and original
Programs. Its program methods compose current live arguments into the shared
GPU recorder. `execution::Binding` retains Qwen inputs, original compiler storage and
readback for the common Step engine. The engine owns Instance activation
and scheduling; no model-specific execution loop lives here.

`native::workspace::WorkspaceLayout` sizes scratch from that Image and builds
Forward data from actual normalized Work and original layer/KV addresses.
Attention retains its compiled eight-partition stride even when the numerical
configuration selects fewer partitions. Norm arguments follow the admitted
original Entry parameter ABI. Original library and attention recipes use the acknowledged live GPU compute
geometry. CPU command fixtures explicitly supply simulated geometry.

The module depends on Image facts and the common GPU Program/Mapping ports.
The activation owner retains code, weights, state, scratch and every command
through accepted work, cancellation drainage or actual reset.

Run the `qwen_native_program` single-request128 case with Cargo via
`os/Cargo.toml` and the canonical `/workspaces/core/mtp-build/cargo` target.
It covers original modules and automatic prefill→decode through the actual
Instance; arithmetic, MMU and device completion there are CPU-emulated.
The retained `native-model-r10` receipt qualifies one original 128/128 GPU
request; this source relocation adds no physical result.

## Public interface

`qwen3::Model` (`validate`), `qwen3::execution::Binding`, and the `native`
and `program` submodules.

## Depends on

`crate::image` for the admitted records, `crate::gpu` for the recorder and
Mappings, `crate::engine` for the Step.

## Test

`./modelos test unit`, plus `tests/qwen3.rs` and `tests/qwen_native_program.rs`.

`forward::compose` owns the transformer operation order for both Image entry
ABIs. `native::model` and `native::paged_ops` supply only their original operand
layouts and Op lowering. The paged block traversal is deleted; it cannot run a
second independent architecture graph. Both lowerings keep the original fused
normalization placement and exact kernel order. The whole Program still belongs
to the same Engine Step. The changed composer needs both original GPU cases
before single-forward cleanup can be marked qualified.
