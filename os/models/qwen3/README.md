# Qwen3 model builders

`Model` binds the admitted Native Image's tensors, dimensions and original
Programs. Its program methods compose current live arguments into the shared
GPU recorder. It contains no allocator, scheduler, transport or owner loop.

`native::workspace::WorkspaceLayout` sizes scratch from that Image and builds
Forward data from actual normalized Work and original layer/KV addresses.
Attention retains its compiled eight-partition stride even when the numerical
configuration selects fewer partitions. Norm arguments follow the admitted
original Entry parameter ABI. An occupancy budget is not a hardware SM count.

The module depends on Image facts and the common GPU Program/Mapping ports.
The activation owner retains code, weights, state, scratch and every command
through accepted work, cancellation drainage or actual reset.

Run the `qwen_native_program` single-request128 case with Cargo via
`os/Cargo.toml` and the canonical `/workspaces/core/mtp-build/cargo` target.
It covers original modules and automatic prefill→decode through the actual
Instance; arithmetic, MMU and device completion there are CPU-emulated.
Physical model output still requires the real guest request/reference receipt.
