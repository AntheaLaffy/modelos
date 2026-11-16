# Model interface

## What it does

Defines the OS side of the architecture boundary. Engine scheduling sees an
exclusive retained runtime binding, the original GPU device and prepared
Program counts. Models implement the runtime; this module imports no model.

## Public interface

`runtime::Runtime` is the compiler/device contract. `Binding` borrows its
already initialized model-owned storage. Image admission returns the same
binding on refusal; model memory, channel and code remain retained.

`RoundSchema` associates an immutable argument type with its model.
`Round::borrow` crosses the interface without allocation or a lifetime change.
A wrong schema is rejected before reading its payload. The implementation
copies the original typed arguments, not a cached Step or an executable hook.

## Dependencies

The shared Image, Work, Version, Step, GPU and resource contracts. A Qwen runtime
slot lives in the existing charged model argument frame and delegates to the
original binding/compiler/device. There is no new allocator, transport, table
or execution loop. Image activation's typed recipe interfaces still need to
join this boundary before the standalone model crate migration is complete.

## Testing

Run `qwen_native_program` and `qwen_program` through `os/Cargo.toml` with the
canonical `/workspaces/core/mtp-build/cargo` target. Existing owner fixtures
exercise admission refusal, foreign-schema refusal, prompt ownership, compile,
post, completion, cancellation and Commit; device math and fences are emulated.
Actual GPU qualification requires the unified `modelos test boot` request.
