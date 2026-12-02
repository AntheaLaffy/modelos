# Original Image modules

`upload::Modules::new` binds the checked Image directory, original Program
payload and actual code Mappings. Its one plan sizes, relocates and uploads
all original modules and callable dependencies through the existing CAB5,
GpuDevice and Step. `finish` requires the exact GPU node and successful whole
activation Step before publishing `Uploaded`; refused work remains retained.
External symbols resolve against the actual exports of retained callable
modules, including `vprintf` in the NVIDIA module named by `__assertfail`.

`Entry`, `Function` and `Registry` in the parent module borrow that same source
identity, uploaded code and charged templates. Qwen consumes this shared
registry; lookup returns the first matching source entry. Architecture-specific
tensor/parameter checks stay in the model.
Entry/function constructors read source identity directly from the admitted
directory, without recomputing module staging offsets.
No model name, shape table, allocator, polling or second loader lives here.
A checked directory or nominal VA alone is no upload/Ready capability.

Dependencies are Image views, the sole CUBIN/entry implementations,
retained Mapping owners and the original Step/Channel contract. Run
`qwen_module_activation`, `qwen_native_program` and `qwen_program` through
`os/Cargo.toml` with the canonical Cargo target. These CPU consumers emulate
physical uploads, math and fences; they do not add a GPU serving receipt.
