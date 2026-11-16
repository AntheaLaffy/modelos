# Runtime model adapters

`activation::Model` selects an architecture from an admitted Image and binds
its original code, tensor and state schema. It supplies state extents and CPU
argument/storage requirements to Image; it neither allocates nor uploads them.
The resulting `runtime::Binding` reaches the same registered Instance, returns
the original resources on refusal, and uses the existing Engine Step/GpuDevice.

Qwen's native and paged numerical backends retain their original builders and
serializers. The paged automatic port currently handles one Request's prefill,
continuation and decode. Other cohorts require native composition; no missing
port becomes metadata-only Ready. Flash's stage and CPU layer builders are
here too; its complete GPU forward/activation remains unfinished.

Dependencies are Image, Memory reservations, resources and the common GPU
Program/Mapping interfaces. Immutable checkpoint/capture input and Python
export tools remain under the repository's root `models/` package.

Use `CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo cargo test
--manifest-path os/Cargo.toml --test qwen_program
actual_image_automatic_prefill128_decode1 -- --exact` (one shell line).
The native regression is `qwen_native_program actual_native_single_prefill128`.
These CPU consumers execute actual module admission, argument/metadata, owner
and Commit code with emulated device math/fences; physical serving is separate.
