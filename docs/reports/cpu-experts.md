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
The safe interface uses borrowed buffers and descriptor-table indices.
The completed raw debugger callback and its test-only command decoder have
been removed; callers use ProductionKernels through CpuKernels.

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
failures remain. The corrected helper opened the debugger in server mode
and allocated one original RAM Object through the existing owner.

`/workspaces/modelos/jobs/cpu-expert-r3/done.json` is the passing real-guest
receipt. It consumed a lane's existing canonical artifact from `d4481116`
without a kernel rebuild. The production callback executed in ring 0 with no
GPU. All 640 gate/up hidden values matched the host production control and
all 2,560 final output floats matched the independent retained reference,
with zero mismatches. The RAM Object was namespace 1, slot 23, generation 1,
physical address 3,772,928, and length 2,202,816 bytes. Its backing remained
owned through guest teardown.

The historical check used the unified `modelos test boot` entry and its
then-existing `--cpu-expert` diagnostic. That option, helper and runtime
export were removed after the check completed; this is a receipt for the
original artifact, not a command supported by the current source.

The fixture manifest used here is
`/workspaces/modelos/jobs/cpu-expert-host-r1/guest-inputs.json`. It names the
retained real Expert blob, the original input data and reference output, the
host hidden-state control, and workspace sizes reported by the Rust backend.
The host control and its raw output remain in the same host job directory.
The input originates in `first-cpu-probe-data.h`; the Expert bytes and final
reference were retained in `build/core-strata/cpu-production`.

The historical guest test used debugger access to invoke the callback. It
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

## Diagnostic retirement, 20:25 UTC

Flash's completed `/workspaces/modelos/jobs/cpu-expert-r4/done.json` records
one additional external no-GPU guest, HTTP 200 and exact 640 hidden/2,560
output values through the synchronous BSP queue adapter, using `332dc7fd`.
Its inputs, memory supervision, guest log and original output bytes remain.
This is not an AP queue merger and is not added to this lane's 3/3/1 totals.

`2f210c8d` removes ExpertCommand, Buffer and mos_cpu_expert from the runtime,
the debugger helper, and only that diagnostic's CLI wiring. The borrowed
Expert/ProductionKernels interface, CpuQueue host control and original
math compiler/role merge remain. No replacement test entry was added. Both
boot help commands and Python syntax checks pass. The first post-removal
host and freestanding checks stop before arithmetic on six Connection/Phase
name errors in the concurrent owner_loop/server move; their raw failures
remain and no current target pass is claimed. Flash retains the AP mailbox
merger; that part of review item 4 remains open.

The follow-up `cpu-expert-no-hook-host-r2` passed after the owner-loop
adoption functions moved to the server: 640 hidden and 2,560 output floats
exact, including all six queued partition Ops. The actual freestanding
role target check also passed in 1.64 seconds. These checks include peer
uncommitted source changes, recorded in the host profile; they are not a
clean-commit/full-build or guest claim. Original failed r1 logs remain.
No new guest or GPU run was started, and AP Mailbox integration stays open.

## Core identity and fence servicing, 21:05 UTC

Flash's `d4d79360` removed the unused platform Mailbox and its function
pointer dispatcher; `aaf9070e` added cache/TLB servicing to worker idle.
Review found that BSP slot zero retained its default APIC ID, so APIC ID zero
on a machine with a nonzero BSP could acknowledge the wrong slot. A busy
ring also never reached the idle service.

`6cffa954` records the actual BSP ID, returns no slot for unknown identities,
and services the exact generation before each Op as well as during idle.
Two identity regression cases and ten existing worker cases pass. The
actual freestanding role check passes in 4.65 seconds. These are CPU mapping
and queue tests plus target compilation; they do not execute privileged
cache/TLB maintenance or prove an AP worker handoff. No Expert arithmetic,
production object or table interface changed, so the healthy numerical
control was not repeated. No new full build, guest or GPU run was started.
Runtime CPU Op production, backend construction and AP provisioning remain
absent; the original guest numerical receipts keep their historical scope.


## Flash final-layer CPU routing, 2026-11-16 00:09 UTC

`flash-cpu-layer-guest-r1/done.json` records one new no-GPU guest, HTTP 200
and exact original final-layer CPU output through the typed Rust
`Layer::new` / `Layer::run` and `ProductionKernels` / `CpuQueue::run_once`.
The actual sole Image was built at `b7adc096`, including the recorded
`os/lib.rs` / `os/models.rs` peer WIP; the framework commit was `92420d9d`.
The Image stayed unchanged through teardown. QEMU exited normally.

| Original after-window | Tokens | CPU pairs | Compared floats | Bit differences |
| --- | ---: | ---: | ---: | ---: |
| `180439` | 8 | 13 | 33,280 | 0 |
| `244256` | 1 | 1 | 2,560 | 0 |
| `371152` | 6 | 7 | 17,920 | 0 |

These are all CPU pairs of original layer 47 in the three retained windows:
21 pairs and 53,760 output floats. All three calls ran in ring 0 and left
unscheduled output rows unchanged. Original IDs and weights retain their
router coordinates; placement comes from the complement of the original
GPU grouping. Expert blobs come from the existing source catalogue and
single model disk, with their physical/logical extents recorded in
`flash-cpu-layer-inputs-r1`. No fresh model/source capture was required.

The first host cohort found 13,174 bit differences, maximum absolute error
1.1920928955078125e-7, confined to singleton Expert groups. Strata dispatches
IQ4_NL down to ggml for these groups; our explicit bridge always selected the
multi-token kernel. `85da128f` preserves original group cardinality and calls
the unchanged singleton dot. Its ggml FP16 table dependency initially stopped
host-r2 and a peer kernel link; `afb01b9a` supplies immutable data captured by
the original ggml initializer, with no conversion implementation in Rust.
All failures and raw logs remain. Host-r3, then the Image-derived whole-Step
host-r4 and typed-owner host-r5, compare this same cohort exactly; they are
successive checks of one cohort, not additional independent model results.

`09ee68bd` derives CPU format/strides/top-k from the admitted Flash Image and
emits existing owner Step nodes. `a0a0716c` / `7ff66af9` provide the typed serial
owner form and validate full-window storage before posting. `b7adc096` /
`92420d9d` add its continuation to the existing boot framework. The debugger
allocates original RAM Objects, calls the actual checked Rust constructors
and model method using retained same-target compiler layouts and actual ELF
disassembly, and reads output bytes. It injects no code and restores no
removed raw callback. Object slots 23/24/25 retain 19,639,936 / 2,690,176 /
11,106,816 bytes through teardown. The boot uses the workspace checkout
without a copied framework tree, under both shared build leases.

The supported recipe is `./modelos test boot --mode flash-cpu-layer --case
/workspaces/.agent-state/lanes/ws/cpu/flash-cpu-layer-guest-inputs.json`, with
`--dry-run` first and `--output` naming a new job. The manifest names the
retained cohort and compiler layout log. Raw guest output, per-case receipts,
RAM Object identities, call disassembly and serial log are under
`/workspaces/modelos/jobs/flash-cpu-layer-guest-r1/`.

This qualifies the serial owner's CPU half of one original MoE layer across
three routing windows. It does not execute router arithmetic, AP dispatch,
GPU Expert/combine work or a complete Flash model request. No performance
number follows. The supervisor used its RSS watchdog (kernel cgroup limit
unavailable), with peak tree RSS 34,507,583,488 bytes including QEMU's 32 GiB
RAM; this is not the Expert workspace peak or a tokenizer heap measurement.
This lane's cumulative real-guest counts are now four starts, four control
HTTP passes, one historical single-Expert pass and one three-window CPU-layer
cohort pass. Flash's external single-Expert receipt remains separate.


## Flash Expert work on every AP, 2026-11-16

`flash-cpu-workers-guest-r2` passes in the no-GPU guest. The actual sole
build is `438bc54c`, including the peer WIP recorded in its build receipt;
the framework is `c60851d9`. All seven online APs execute original Expert
work through `Assignment` / `ProductionKernels`, with the owner posting
original token-row ranges through `CpuPool` over the per-AP SPSC queues.
The first window's completion counts are 2/2/2/2/2/2/1; the six-token window
assigns one pair to each AP. The one-token window has only one CPU pair.
Each completion records the actual matching core slot. All assignments
acknowledge stop, and each original pair has exactly one writer. Private
unscheduled rows remain untouched. The owner waits for each ticket before
advancing; no parallel overlap or timing improvement is claimed.

Across the same 8/1/6-token final-layer windows, all 21 CPU pairs / 53,760
floats are bitwise equal to both `flash-cpu-layer-guest-r1` and the original
Strata references, with zero differences. All calls run in ring 0. RAM
Objects retain 26,080,192 / 2,808,704 / 13,870,336 bytes through stop and
teardown; these extents are not peak memory. GDB and the worker exit zero;
one real guest starts and returns HTTP 200. This is a further execution
form of the same cohort, not another independent model reference.

`46e80ff0` supplies typed dispatch and row scheduling; `0fe98766` checks the
same interfaces with seven host threads. Flash's `524924e7` owns the actual
AP-loop hook in `processor.rs`; CPU changed neither that file nor worker.rs.
`9de0672e` / `f0b306f6` provide the existing boot mode's AP caller and call
receipts. The first AP guest stops before arithmetic because `2370b4f7`
incorrectly treats the fence's Invalid return encoding, zero, as success.
Forward fix `c60851d9` requires the actual all-ack success encoding 255 and
records each returned wake status. Both attempts and raw evidence remain.
There is no injected executable, arbitrary callback, new arithmetic or
second kernel. The supported manifest is
`/workspaces/.agent-state/lanes/ws/cpu/flash-cpu-workers-guest-inputs.json`.

Cumulative own real-guest counts are six starts and six control HTTP passes:
one historical single-Expert pass, one serial final-layer cohort, one AP
cohort and the retained earlier failures. External Flash receipts remain
separate. This completes AP dispatch for the retained final-layer CPU half;
recorded-router coverage of every layer, router arithmetic, GPU combine and
a full Flash request remain separate work.


## Earlier-layer reference coverage

The raw 6,088,218,372-byte matrix recording contains 144 selected layer plans
across three windows. `cpu_layers_audit` verifies each plan's adjacent start
and end annotations and checks page publications against the actual named
input/ID/output spans before their next writer. All 141 non-final layer
instances have zero intersecting page records in that interval. Their
pointers are reused by successive layers. Only the final layer of each
window has the retained window-fence publication. The raw audit lives in
`/workspaces/modelos/jobs/flash-cpu-layer-publications-r1/`. No every-layer
numerical result follows from those three final snapshots.

The optional original-engine `cpu_layers` capture reads each CPU-completed
layer before reuse using the existing published observer's exported ABI and
GDB. It retains exact router IDs/weights and original GPU grouping as data;
it runs no replacement router. Dry-run binds all five actual observer entry
addresses. An actual two-tier-callback control and delivered program SIGTRAP
pass through the same debugger helper. Global SIGTRAP forwarding failed at
loader startup and the generic-stop classification initially failed; both
raw failures remain beside the successful siginfo-based continuation. These
are debugger/coverage checks, not a new original-model or ModelOS guest pass.
The new reference capture and every-layer no-GPU checks remain pending.
