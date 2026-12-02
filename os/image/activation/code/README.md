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

Native park now retains the same immutable module VRAM objects, mappings/VA,
relocated source and original Uploaded capability. Acceptance, state and weight
mappings retire normally. Their old model view is hidden before weight retirement;
wake binds fresh tensor mappings into the same private metadata frame and hands
the current tensor upload's actual drained channel to new Resources. Its serial
follows both uploads; no synthetic code-upload fence is created. This retains
module VRAM while parked (reported separately as resident_code_objects/bytes),
not weights or KV. Unload retires everything, and pressure eviction retires the
parked Code before its Body/payload can be released. A graph Body retains its own bank mappings, VRAM backing and RAM pool across
park; pressure retires those mappings before the source arenas.

Both Image formats use `Code::new` and retained modules use `Code::bind_model`.
Only the format projection selects the Program list, payload and tensor views;
module preparation, allocation and the joined activation Step are shared.
A graph wake rebinds the original Body aliases and RAM-pool mappings here;
a successful bind consumes that pending rebind before any Resources wait.
