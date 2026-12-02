# Production CPU Experts

## What it is

`cpu.rs` is the public interface. `Expert` borrows one packed weight blob,
input rows, exclusive scratch and output. `Format::layout` derives byte spans
and alignment from the admitted dimensions and the vendor ABI. The build
extracts Q2 scratch capacity and layout from the unchanged production headers;
no vendor geometry is repeated in Rust.
Callers borrow completed values through `Expert::output`; scratch stays in the backend.

`dispatch.rs` is the per-AP side: one `Assignment` per Instance ring on a core,
holding its `CpuQueue<1>` worker and a borrowed `CpuKernels` body, plus
`poll(core)` for the AP loop and `online_workers()` for the owner's sizing.
Each AP visits every registered ring before waiting. When none has work, it
uses the next descriptor's atomic state word with the bounded platform address
wait; a pending kernel stays runnable. The bound also keeps other rings,
registration stops and cache/TLB rendezvous serviced. An AP with no registered
ring waits on the rendezvous request word instead of halting.

Expert arrays implement `CpuKernels` directly; every AP uses the same borrowed
kernel body and registration path until its last completion. `Op::Cpu`
uses `Kernel::Expert` as its kernel ID and the table index as `args`. Each Op
runs the complete Expert over its token rows using the unchanged Strata or
ggml production functions. Results are unweighted Expert outputs;
the routing combine belongs to the caller.

`set_routed_tokens` retains the original Expert group
size when queue Ops split token rows. For an IQ4_NL singleton group this
selects the unchanged ggml dot, matching Strata's default dispatch; a group
of several routed tokens keeps its multi-token entry. The build links the
FP16 table initialized by the original ggml host library as immutable data.
No table-conversion arithmetic or runtime constructor is added. Callers
without group metadata retain the explicit entry they selected before.

The owner retains the Expert table, mappings and exclusive buffers through
completion. Role-core initialization enables vector state once. The backend
performs no allocation or task/FPU transition. It has no raw command decoder
or diagnostic-only callable entry.

Flash's walk derives formats and layouts from the admitted Image and checks
CPU capability once when it binds. `models/src/flash/cpu_layer.rs` consumes the
existing grouped source intervals or window routing and gathers bounded
scratch batches over the same production kernels. `Expert::new` is an unsafe
borrow of that admitted layout and its aligned buffers; it does not repeat
capability or internal geometry checks for each batch.
The same three-window original final-layer cohort passes all 53,760 CPU
output floats on all seven actual AP workers, bitwise against both the
serial guest and Strata. The owner drains each exact ticket through
its ring's `CpuDevice`, and each AP picks its own ring up in `ap_idle` by calling
`dispatch::poll`; private scratch/output and the published table remain pinned
until every Assignment acknowledges stop. This proves AP execution, with no
overlap or performance claim. See the numerical report for the artifacts and
limits; every-layer and full-model execution remain unqualified.

## Public interface

`Kernel::Expert` (the complete Expert Op), `Format`/`Layout` (byte spans and
alignment from the admitted dimensions and the vendor ABI), `Expert` (one
packed weight blob, input rows, exclusive scratch and output),
the Expert array (the table `Op::Cpu` indexes through `args`), and
`available()`. `dispatch::{Assignment, online_workers, poll}` is the AP side.

## Depends on

`kernels/capture/cpu.py` compiles the unchanged NVFP4, IQ, Q2 and ggml
translation units, with musl's production `expf`. The canonical builder merges
that object into the sole role runtime. Rust supplies the C++ local-static
synchronization and the role's fixed AVX2/no-gather/no-environment policy.

`engine::worker::{CpuKernels, CpuQueue}` and `engine::step::{Op, Rows}`; the
C++ backend `kernels/capture/cpu.py` builds; `engine::cpu::ffi` for the
vendor ABI. It knows no Step policy, Request or router.

## Test

The host numerical control is the `cpu-expert-check` example in `tests/`.
It checks a real packed Expert against retained reference bytes: the full
Expert and its token row partitions use the same CPU queue.
It verifies the exact completion Ticket and consumes each slot before reuse.
The historical no-GPU Expert receipts are recorded in
[the numerical report](../../../docs/reports/cpu-experts.md). The completed
debugger-only runtime entry and helper were removed. A host pass does not
qualify AP dispatch, a real guest, GPU arithmetic or a full model request.
