# Original module activation

`Code::new` consumes the tensor owner's original drained Channel. `poll` maps
every full Image module and charged staging/control storage through the same
Space/MMU. It calls the existing Qwen Modules loader and upload builder, then
executes its original one GPU Op in the exact whole Step. Only its finish
capability admits `uploaded`; allocation, parsing and PTE publication do not.

Model, mapping references, Prepared and Uploaded have stable disjoint charged
storage. Failed and pending objects, map tickets, channel and work are retained.
There is no second loader, CUDA compiler, device transport or polling loop.
Templates, local/KV/input resources and the final Instance binding follow.

Run the canonical kernel-feature check and original `qwen_module_activation`
CPU fixture. It simulates upload/MMU hardware; the changed-source GPU guest
must separately qualify real mapping, relocation and the final SYS release.
