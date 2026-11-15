# Native entry and input resources

`Resources::new` consumes Code's original drained channel and genuine Uploaded
capability. `poll` uses the same Space/MMU, CE/GpuDevice and whole Step to
initialize shader-local and private KV backing. It retains original validated
Entry/Function templates and every Mapping in disjoint charged storage.
Partial or unknown resources remain owned on failure; no Drop frees or resets.

The native causal input port admits family 0. Its Image supplies dimensions,
row/batch/context limits and KV geometry. No Request is reserved at activation.
Only after the complete initialization fence may PoolSource, owned Inputs,
NativeInputs and coherent Readback (-1 initially) pass to the Binding factory.
Metadata sizing and serialization share one ABI layout implementation.

Two disjoint 4 GiB VA leases supply driver windows, not physical mappings.
NativeContext v2 carries no windows; the original first model Program binds
these and the initialized local pool through initialize_context. Context
setup, round storage, final Binding and model arithmetic still follow.

Use canonical kernel-feature checks and the original registry/metadata/Step
CPU tests. The single-request consumer checks prefill, canonical Commit and
decode within the charged arena. Simulated MMU/DMA never qualifies hardware;
the changed-source GPU guest must confirm the actual initialization Step.
