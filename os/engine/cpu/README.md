# Production CPU Experts

`cpu.rs` is the public interface. `Expert` borrows one packed weight blob,
input rows, exclusive scratch and output. `Format::layout` derives byte spans
and alignment from the admitted dimensions and the vendor ABI. The build
extracts Q2 scratch capacity and layout from the unchanged production headers;
no vendor geometry is repeated in Rust.

A worker owns a `ProductionKernels` table until its last completion. `Op::Cpu`
uses `Kernel` as its kernel ID and the table index as `args`. `Expert` operates
on token rows; `GateUp` and `Down` operate on projection row ranges, with
`QuantizeInput` and `QuantizeHidden` between phases. Every phase calls the same
Strata or ggml production function. Results are unweighted Expert outputs;
the routing combine belongs to the caller.

The owner retains the Expert table, mappings and exclusive buffers through
completion. Role-core initialization enables vector state once. The backend
performs no allocation or task/FPU transition. It has no raw command decoder
or diagnostic-only callable entry.

`kernels/capture/cpu.py` compiles the unchanged NVFP4, IQ, Q2 and ggml
translation units, with musl's production `expf`. The canonical builder merges
that object into the sole role runtime. Rust supplies the C++ local-static
synchronization and the role's fixed AVX2/no-gather/no-environment policy.

The host numerical control is the `cpu-expert-check` example in `tests/`.
It checks a real packed Expert against retained reference bytes: the full
Expert and all six quantize/projection partition Ops use the same CPU queue.
It verifies the exact completion Ticket and consumes each slot before reuse.
The historical no-GPU Expert receipts are recorded in
[the numerical report](../../../docs/reports/cpu-experts.md). The completed
debugger-only runtime entry and helper were removed. A host pass does not
qualify AP dispatch, a real guest, GPU arithmetic or a full model request.
