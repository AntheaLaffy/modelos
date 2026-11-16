# Original Qwen Programs

## What it is

The compiler from admitted Image modules to one GPU Op: it loads the modules,
relocates them into a private source frame and encodes the CAB5 batch.

`image::modules::upload::Modules` is the one module-loading interface. It sizes all original
Image modules, binds their actual code Mapping owners, resolves declared device
functions, relocates in one charged private source frame and encodes one CAB5
batch. `Prepared::node` joins the existing activation Step; `submission` uses
its existing GpuDevice. `finish` checks that exact GPU node and the whole Step
before returning `Uploaded` and reusable upload storage. No empty/CPU-only Step
can publish entries, and cancellation/failure retains the original owner.

Image owns `Entry`, `Function` and `Registry` over those loaded modules and
charged templates. Qwen and Flash both use the one
`gpu::program::KernelBinding` for original module/entry/template admission;
each keeps its selected Image identity and source checks. The Model builders emit the whole current forward
Program into existing private Storage. Neither loading nor forward compilation
owns allocation, polling, placement or a second channel/transport/owner loop.
Dependencies are Image/Model, the one Cubin loader, CAB5 encoder, Mapping and
Step/GpuDevice. The unsafe preparation boundary requires actual coherent CPU
aliases, initialized mappings and exclusion of unrelated writers through drain.

Run qwen_native_program and qwen_module_activation via
models/Cargo.toml with CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo. Original
Image/module ABI is real CPU work; aliases, MMU, device copies/math and release
are simulated. Physical upload/boot/model activation are not thereby qualified.

## Public interface

`Compiled` (`root`, `kernel_count`, `product`) and the `compile_*` entry points
on `Model`.

## Depends on

`crate::image::modules::upload::Modules`, `modelos_core::gpu` for mappings and the
pushbuffer, `modelos_core::engine` for the Step it builds into.

## Test

`cargo test --manifest-path models/Cargo.toml --test qwen_program`; the named
regressions are `actual_image_automatic_prefill128_decode1` and
`actual_native_single_prefill128`.

Native model-shaped kernels take dynamic shared-memory bytes from the selected
Image's original compiler record. Legacy records with no resource hint retain
the existing factory recipe. Argument ABI and actual ELF/hardware admission
remain in the same encoder; model size does not select a second forward path.

The same Storage may retain optional coherent timestamp reports. Native plans
use the shared Sequence/device timing port; cache reuse also matches the report
address. Timestamp reports and final ticket remain ordered in the one submission.
The sampler still writes each i64 token directly to coherent RAM; retiring its
CPU alias is not an extra GPU copy or download. Actual device time and owner
waiting must be recorded separately before attributing the remaining step cost.
