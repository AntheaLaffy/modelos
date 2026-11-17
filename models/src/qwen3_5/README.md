# Qwen3.5 native architecture

`gdn::Specialization` describes the original SGLang entries selected for the
Image. Its decode tail takes owner-retained mappings for the projections,
state, slot indices, weights and scratch. It emits convolution/unpack,
recurrence and gated RMSNorm into the common `gpu::program::Sequence` through
`Invocation::record`. Triton's specialization and the checkpoint supply all
dimensions; no allocation, scheduling, state commit or device arithmetic lives
here. Input and output recurrence Version banks may differ. The final norm
may reuse dead projection scratch, as the original worker does.

The full tensor binding, attention, NVFP4 MLP/head and Runtime integration are
still being implemented. This module alone is not a servable model.
Flash's Strata-specific GDN ABI remains separate; both use the common cubin
loader, KernelBinding, Mapping and Program recorder.

`python3 -m models.qwen3_5.capture INVENTORY --output OUTPUT` reconstructs the
source specialization and operand fixture from a retained inventory. It joins
Triton tensor metadata to the witnessed function and checks the entry's actual
ELF parameter layout. It neither initializes CUDA nor changes kernel bytes.
The small fixture records original B3 operands and three complete parameter
banks; their source provenance is in `tests/fixtures/qwen35-gdn.json`.

Run `qwen35_gdn` through `models/Cargo.toml` with the canonical Cargo target.
Set `MODELOS_GDN_CAPTURE` to the original kernel-capture directory and include
the ignored original-ELF case to inspect the retained binaries. All cases are
CPU checks of parameter construction and actual Mapping bounds. They do not
establish GPU execution, state initialization, numeric agreement or B16 serving.
