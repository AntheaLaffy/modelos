# Original Image modules

`upload::Uploaded::load` binds the checked Image directory, original Program
payload and actual code Mappings. Each distinct original module is relocated
in one reusable CPU scratch buffer, then written through the GPU owner's
fenced, uncached BAR1 window. The owner drains the posted stores before
publishing Uploaded. Scratch is retired immediately; code has no retained RAM
DMA source, command mapping or module-upload Op.
External symbols resolve against the actual exports of retained callable
modules, including `vprintf` in the NVIDIA module named by `__assertfail`.
Kernel and function lookup borrow one parsed ELF symbol/string table per walk.
Each relocation section reuses its table for all records. The same table bounds
and symbol-name checks remain in the loader.

`Entry` and `Registry` in the parent module borrow that same source
identity, uploaded code and charged templates. Qwen consumes this shared
registry; lookup returns the first matching source entry. Architecture-specific
tensor/parameter checks stay in the model. A checked directory or nominal VA
alone is no upload/Ready capability.

Dependencies are Image views, the sole CUBIN/entry implementations, retained
Mapping owners and the GPU owner's BAR1 mapping. Run `qwen_module_activation`,
`qwen_native_program` and `qwen_program` through `models/Cargo.toml`. These CPU
consumers substitute hardware and do not supply a GPU serving receipt.

The Body's charged Program table retains each parsed CUBIN, kernel, relative
entry resources and first module owner. Initial parsing groups records by
module extent and restores directory order; all later allocation, mapping,
relocation and template binding read those records. Binding supplies the real
code/constant addresses and driver windows without parsing requirements again.
The owner constructs templates only for dispatchable entries. Callable modules
stay in `Uploaded` with their original code Mappings; `resolve` reads their ELF
exports directly for relocation, without a second function record or registry.

Template binding walks Uploaded's admitted module and retained Mapping slices
in directory order and calls `Entry::after_module_upload` directly. There is no
second indexed module lookup or template-binding wrapper after upload. The
allocation layout stays with Code; Uploaded retains only modules and mappings.
