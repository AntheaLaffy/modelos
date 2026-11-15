# Production CPU Experts in Rust

The production `CpuKernels` implementation is `os/engine/cpu.rs`. It calls
unchanged Strata NVFP4, IQ and Q2 kernels and ggml quantizers directly through
their published C++ ABI. The old C bridge and generated pool fragment are no
longer built. The bridge, descriptor validation, workspace ownership and C++
local-static support are Rust. Q2 workspace size, alignment and capacity come
from the vendor headers at build time.

The canonical builder links `production.o` into the one role runtime. Every
role core enables its vector state once after its IDT is installed. There is
no allocation, task switch or FPU ownership transition in an Expert operation.
The safe interface uses borrowed buffers and descriptor-table indices; the
platform function mailbox also has one callback over the same backend.

## Numerical evidence, 2026-11-15 UTC

CPU tests: the nine existing worker tests passed. One separate host numerical
control passed for a real IQ3_XXS gate/up and IQ4_NL down Expert. It exercised
the original CpuQueue, projection row partitions and the mailbox callback.
All 2,560 output floats were bit-exact to the retained reference output. Row
partitions and the callback also matched all 640 hidden values. This host
control is not a guest result.

Real guests: three no-GPU boots, each with the original first HTTP 200. The
first two numerical harness attempts failed before Expert execution: the
QEMU debugger socket initially used client mode, and then the diagnostic
tried the text heap before that optional heap had been reserved. Both raw
failures remain. The helper now opens the debugger in server mode and
allocates one original RAM Object through the existing owner.

`/workspaces/modelos/jobs/cpu-expert-r3/done.json` is the passing real-guest
receipt. It consumed Codex's existing canonical artifact from `d4481116`
without a kernel rebuild. The production callback executed in ring 0 with no
GPU. All 640 gate/up hidden values matched the host production control and
all 2,560 final output floats matched the independent retained reference,
with zero mismatches. The RAM Object was namespace 1, slot 23, generation 1,
physical address 3,772,928, and length 2,202,816 bytes. Its backing remained
owned through guest teardown.

The unified entry is:

```sh
./modelos test boot --cpu-expert <fixture-manifest> --dry-run
./modelos test boot --cpu-expert <fixture-manifest> --output <fresh-job-directory>
```

The fixture manifest used here is
`/workspaces/modelos/jobs/cpu-expert-host-r1/guest-inputs.json`. It names the
retained real Expert blob, the original input data and reference output, the
host hidden-state control, and workspace sizes reported by the Rust backend.
The host control and its raw output remain in the same host job directory.
The input originates in `first-cpu-probe-data.h`; the Expert bytes and final
reference were retained in `build/core-strata/cpu-production`.

The guest test uses debugger access to invoke the production callback. It
qualifies Expert arithmetic in the no-GPU guest; it does not qualify the
full Flash owner graph, an AP's queue integration, GPU arithmetic, a model
request or performance. No benchmark settings, model Images, design or paper
were changed. The supervisor reported RSS-watchdog enforcement and
`kernel_memory_limit=false`; its memory report is retained with the job.

## Queue preparation, 20:20 UTC

`cpu-expert-queue-host-r3` passed with the original production object: one
full Expert and all six partition Ops used one CpuQueue, with exact Tickets
and no extra completion. All 640 hidden and 2,560 output floats matched.
The first two raw attempts remain: a Ticket width compile error and a host
allocation failure before arithmetic. The latter exposed freestanding text
allocator exports in a normal host dependency; `8e47383a` restricts those
six cfg sites to actual freestanding kernel builds. The actual
`x86_64-unknown-none` role target check then passed in 11.07 seconds. The
filtered text command ran zero tests and is not counted as passing cases.

These are host arithmetic and target compilation results, with zero new
guests. Flash's `332dc7fd` moves the raw debugger entry to cpu.rs and calls
CpuQueue::run_once, but still retains the exported C entry and the separate
platform Mailbox. It does not complete review item 4's AP queue merger or
removal of diagnostic runtime code. Flash owns that cutover and the pending
canonical r25 build/guest; this lane has not started a duplicate. Historical
guest counts remain three starts, three HTTP passes and one exact Expert.
