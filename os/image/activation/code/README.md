# Original module activation

`Code::new` reserves immutable module Objects, model metadata and temporary
relocation scratch while tensor DMA runs. `poll` maps and relocates modules and
advances the GPU owner's BAR1 map/readback beside that DMA. It binds tensor
views and publishes Code completion only after the original tensor fence. The shared
CUBIN loader relocates one distinct module at a time, then CPU stores write
its fresh VRAM Object through the write-combining BAR1 mapping using aligned
64-bit stores, followed by
byte stores for a partial tail. The existing fence/readback drains the writes
before Uploaded is published.
Scratch retires immediately. The old retained RAM DMA source, command buffer,
two GPU mappings and module-upload Op are removed for both Image formats.
The tensor Step/channel continues to Resources' initial local/KV Move.

Model, mapping references and Uploaded have stable disjoint charged storage.
One ordered RAM layout computes the offsets and maximum alignment. Native
binding keeps those exact part/reference offsets for first activation and wake.
Failed and pending objects, map tickets, channel and work are retained.
Templates, local/KV/input resources and the final Instance binding follow.
The completed upload serial is Code's sole completion state. Retirement clears
it before unmapping; park retains it with the original uploaded modules.

Native park retains the immutable module VRAM Objects, mappings/VA and
Uploaded capability. Acceptance, state and weight mappings retire normally.
Wake binds fresh tensor mappings into the same private metadata frame; its
serial follows the current tensor upload. Unload retires everything, and
pressure eviction retires parked Code before its Body/payload can be released.
Graph wake rebinds the original Body aliases and RAM-pool mappings here.

Both Image formats use `Code::new` and `Code::bind_model`. Only the format
projection selects the Program list, payload and tensor views. Body caches the
immutable module layout and ordered asks in its charged Program table.
Run the kernel role build and focused module activation tests. The device
check must confirm retained BAR translations, original module relocation and
first GPU execution on the changed source; no hardware gain is claimed.

Code reads module extents and owner indices from the Body's parsed metadata.
Each first owner allocates, maps and relocates once; aliases reuse its mapping.
Uploaded borrows the same parsed entries for Resources and wake bindings, which
only relocate cached relative resources and create the current constant bank.
