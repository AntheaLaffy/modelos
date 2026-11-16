# Runtime model adapters

## What it is

`activation::Model` selects an architecture from an admitted Image and binds
its original code, tensor and state schema. It supplies state extents and CPU
argument/storage requirements to Image; it neither allocates nor uploads them.
The resulting `os::model::runtime::Binding` reaches the same registered Instance, returns
the original resources on refusal, and uses the existing Engine Step/GpuDevice.

Qwen's native and paged numerical backends retain their original builders and
serializers. The paged automatic port currently handles one Request's prefill,
continuation and decode. Other cohorts require native composition; no missing
port becomes metadata-only Ready. Flash's stage and CPU layer builders are
here too; its complete GPU forward/activation remains unfinished.

## Public interface

`activation::Model` and `os::model::runtime::Binding` beside `qwen3::` and `flash::`.
Each family's `mod.rs` is its public surface; `os::model::runtime` dispatches to them.

## Depends on

Dependencies are Image, Memory reservations, resources and the common GPU
Program/Mapping interfaces. Immutable checkpoint/capture input and Python
export tools remain under the repository's root `models/` package.


## The Program compiler

The Qwen3 Program compiler binds dispatchable entries and callable-only device
functions separately from the actual Native Image, through the sole CUBIN
loader, retaining their actual mappings. `compile_greedy` links a complete
original forward plus token selection; `compile_forward` links an intermediate
prompt chunk and returns hidden state. The resulting `Compiled` retains the
Image, original Work batch, code dependencies and private staging, and builds
one GPU Op in the existing Engine Step. It does not post, advance KV, publish a
Commit or create another owner loop.

`compile_native` consumes the original 0.6B inference Forward and owner-selected
last rows. Its kernel roles bind to the complete selected Image records. The
GPU Program recorder links compute runs and CAB5 copies into one pushbuffer:
intermediate producers use distinct signals and device acquires, and the final
QMD alone publishes the ticket's release.

## Test

Use `CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo cargo test
--manifest-path os/Cargo.toml --test qwen_program
actual_image_automatic_prefill128_decode1 -- --exact` (one shell line).
The native regression is `qwen_native_program actual_native_single_prefill128`.
These CPU consumers execute actual module admission, argument/metadata, owner
and Commit code with emulated device math/fences; physical serving is separate.
