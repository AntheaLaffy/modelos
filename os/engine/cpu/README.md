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

`ExpertCommand` and `mos_cpu_expert` expose that backend to a debugger, which
has no ring to post into: the entry builds one `Expert` and runs it through
the same `CpuQueue` with `run_once`, so the arithmetic uses the worker implementation. This synchronous
BSP call does not establish AP dispatch or retire the platform mailbox. It is the only `extern "C"` here, and it is a diagnostic
seam, not the runtime's path: the runtime posts `Op::Cpu` and a role core
drains the ring. The owner retains the descriptor, mappings and exclusive
buffers until the call returns. Role-core initialization enables vector state
once. The entry performs no allocation or task/FPU transition.

`kernels/capture/cpu.py` compiles the unchanged NVFP4, IQ, Q2 and ggml
translation units, with musl's production `expf`. The canonical builder merges
that object into the sole role runtime. Rust supplies the C++ local-static
synchronization and the role's fixed AVX2/no-gather/no-environment policy.

The host numerical control is the `cpu-expert-check` example in `tests/`.
It checks a real packed Expert against retained reference bytes: the full
Expert and all six quantize/projection partition Ops use the same CPU queue.
It verifies the exact completion Ticket and consumes each slot before reuse.
`tests/cpu_expert.py` supplies the numerical helper to the unified boot entry;
fixture data and comparisons stay outside the runtime. A host pass does not
qualify a real guest, GPU arithmetic or a full model request.
