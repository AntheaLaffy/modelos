# GPU Program construction

`KernelBinding::after_module_upload` binds an original full module and entry
through the one CUBIN/entry implementation. Qwen and Flash keep their selected
Image identity around this shared code/template binding. The unsafe caller
must retain the real uploaded code, Mapping, constant windows and template.
Construction supplies no upload fence or Ready transition.

`Sequence` records ordered compute and copies in one pushbuffer; `Storage`
borrows charged descriptors, commands and coherent release. Neither selects
models or placement, allocates Objects, submits work, or polls devices.
Dependencies are the original CUBIN ABI, entry/launch/DMA encoders and fenced
Mapping owners. Model adapters own argument semantics and source admission.

Use the existing `qwen_module_activation`, `qwen_native_program` and
`flash_program` Cargo targets through `models/Cargo.toml`, with the canonical Cargo
target. Their physical aliases, uploads and fences are CPU-emulated. Retained
guest receipts qualify only their recorded source and request boundary.

`Sequence` is the only public Program recorder used by both model compilers.
Dependent-QMD run state and invocation encoding are private parts of that
recorder, not a second `List`/`Append` construction interface. Existing entry,
root, acquire and CAB5 encoders remain the hardware mechanisms it uses.
