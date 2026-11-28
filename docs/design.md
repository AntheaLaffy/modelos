# ModelOS design

This file states the design the operator's words define. The words themselves
are the raw record in the operator's instruction log (private), and they govern; the numbers
below are quote numbers there. Where the code stands against this design is
`docs/design-status.md`. What happens next, in order, is `docs/todo.md`. Only
the coordinator edits this file (quote 37).

The design adopted on 2026-11-01 and the path from it to here are kept
unchanged in `docs/history/design-2026-11-01.md`. Where that record differs
from this file, this file holds.

## 1. The goal and the bar

- Performance first, with a significant advantage over existing systems;
  isolation is out of scope (41). The standard is an OSDI best paper (188).
- The key scenes are Flash and the 27B (358), each built against its hardware
  ceiling (356, 376).
- Every number has a receipt, and performance beats the best framework, built
  on that framework's own algorithms and policies (382, 388). No tuning before
  the algorithms match theirs (387).
- One configuration and one shape a model, on real agent traffic, never
  synthetic fixed inputs alone (383). The 0.6B and 8B are not continued (383).

## 2. The thesis

The OS is built around the execution semantics of the workload: model-specific
rather than general, on real workloads, for inference and training (8, 9). The
units a model runs in differ from processes and pages, and they change with
load rather than being fixed (101):

- work is a Request (in training, a Job) moving through Steps;
- memory is tensors, KV blocks and Experts;
- lifetime is a model's.

A traditional OS has control but not the workload's semantics, so its policies
are blind. A user-space engine has the semantics but not control of physical
memory, copy engines or GPU page tables. ModelOS has both, so its policies can
be richer and more precise (262, 265). Policies become functions between Steps
that write tables; this is policy and mechanism separation applied to model
serving.

## 3. The system: no Linux, one Rust core

- ModelOS boots directly. Firmware or a bootloader loads its image and jumps
  into it; no Linux runs before or beside it (96, 108).
- It runs in ring 0 with no process, virtual-memory, page or file abstraction
  (24, 96).
- From the Linux source it keeps only early boot code compiled into ModelOS:
  the x86 boot header, the decompressor, E820 and ACPI discovery, starting the
  other cores. Driver code brought from Linux may stay as it is; the
  abstractions it brings that this design does not need are removed: processes,
  VFS and the page cache, sockets, the scheduler, kthreads, softirq and timers
  (269).
- The runtime core is Rust wherever possible: the owner loop, Step engine, GPU
  control, memory and tiers, offload, policies, network and text (268). C stays
  only at the early-boot interface and where a vendor ABI header requires it.
  Python is for build-time tools, capture and evaluation, never the runtime.
- Every device that takes part in inference runs under one mechanism, not only
  the GPU (5, 47, 66, 98).

| Traditional abstraction | ModelOS |
|---|---|
| Process, thread | A Request (in training, a Job) is the unit of admission, scheduling, memory and cancellation. A Step is one round over a batch. Cores run Ops, and the owner changes what each core does between Steps. No threads, no context switch. |
| CPU scheduler | At each Step the owner decides from load which Requests enter, how they are chunked, and which core or device runs each part. |
| Virtual memory, pages, allocators | Model objects: tensors, KV blocks, Experts, gradients, Programs. The OS allocates them, moves them between VRAM, RAM and disk by load, and frees them with their Request, Step or model. Faults are a mechanism the OS may use on its model objects (169). |
| File | Every model object has a current location: VRAM, RAM or disk extents. Moves are DMA Ops through polled queues. |
| Socket, softirq, TCP/IP | A Request has a stream. A small TCP stack runs inside the owner's loop on a polled NIC ring. |
| Interrupts, timers, RCU, workqueues | Polled completion words and rings, the TSC for time, one wake path for idle. |
| GPU driver | Bring-up is captured and replayed at boot. After that, the OS drives channels and doorbells directly and manages VRAM and GPU page tables at run time; GSP stays as firmware, spoken to only where the hardware requires it. |
| libcuda, Python, engine | The OS programs the GPU itself (109): it loads compiled kernels, builds launch descriptors and push buffers, maps memory through its own page tables, fences with semaphores and moves data with the copy engine. HTTP and the tokenizer run in the owner's loop. |

## 4. Objects and how they run

- An **Image** is what a model starts from: Programs, CPU kernels, weights,
  tokenizer and an initial placement.
- An **Instance** is a running model. Its placement, Programs in use, cores
  and, in training, its weights change while it runs. It can be saved back as a
  new Image.
- A **Request** holds its slots, budget and stream. A **Job** is the same for
  training: forward, backward and optimizer Steps, with gradients that live for
  a Step (9).
- A **Step** is built by the owner each round from the current batch, routing
  and placement, as a graph of **Ops**: GPU kernel launches, CPU kernels over a
  row range, data moves between tiers, network frames.
- Activating a model is itself one Step of disk and DMA Ops, the same path for
  a native and a graph Image (374, 377).

What changes with load: batch membership and chunking, every Step; the graph
itself, since Expert routing depends on the data and work moves between CPU and
GPU as their queues grow; placement, with hot Experts and KV moving up, cold
ones down, and models becoming resident or parked; how many cores do what,
down to sleeping when idle; which kernels run, with what grid and arguments,
for each shape. None of this creates a process, takes a page fault or wakes a
thread: it is Ops the owner posts between Steps.

How it runs: every device has the same two calls, post an Op and poll for its
completion. The owner core loops: poll the NIC ring, then TCP, HTTP, tokenize
and admit; build the next Steps from load; poll completion words and advance
them, ringing the GPU doorbell, posting moves and handing CPU kernels to
workers; when a Step ends, detokenize and send. Worker cores spin on descriptor
rings and run CPU kernels. Small model, offload and many models are the same
engine with different graphs.

## 5. The framework (170 to 177)

Layers, and different scheduling policies on them (170); the best and most
general design, with little per-model adaptation code and nothing ad hoc
(171); better than Strata (172); hardware mechanisms used where they help
(173); the algorithms first (174). A general framework that is easy to
extend at run time (399): a new model is data, and new policies and kernels
join a running system without a rebuild. Nothing here names a model.

1. **Requests are tokens catching up.** A Request has tokens computed and
   tokens including speculation. Prefill, decode, prefix reuse and speculation
   are one rule. Admission has two levels: capacity (who is active, with memory
   reserved) and rows (who runs in this Step).
2. **A Program is the canonical GPU form.** A Program is a pushbuffer template
   with named patch points, one per architecture and shape class. Two producers
   make the same artifact: capture from a production engine, and composition
   from registered kernels. Both GPU paths stay supported (137), and the owner
   picks prefill or window for each Step at run time (377). Inside a Step
   everything dynamic is data.
3. **A Step is a small descriptor:** row map, table pointers, table version.
   Rows are data, so any mix of Requests and speculative lengths runs on one
   Program.
4. **Join replaces Select.** `Join(group, keys, strategy, table)` works on all
   keys of all rows at once. Strategies: `resident` (decided on the device),
   `probe` (hits in VRAM, a share over PCIe, the rest on CPU workers) and `scan`
   (stream a whole layer behind compute). A policy picks the strategy and
   writes the split table; the mechanism only reads it.
5. **State has versions.** A Step writes shadow state and `Commit(n_keep)` is
   an Op. Verify windows, draft KV, recurrent state, prompt checkpoints and
   parking all use it.
6. **Memory.** Object groups are declared by the Image as data. Tiers are
   VRAM, pinned RAM and disk; `Move` is a batched Op overlapping compute,
   published at its fence. One VRAM budget arbitrates between groups, and each
   Instance has its own VRAM and RAM budget, so one model cannot take memory
   from another (186). Park goes through `Move` and `Commit`, the tiers are one
   service, and every disk read takes one path (377).
7. **Policies produce tables.** The hooks `fill`, `observe`, `plan`, `route`
   and `batch` run between Steps and write tables the mechanisms read; they run
   on no token path. Each Instance names its policies. Every policy goes
   through a table (377).

**Per-model code.** One catalogue entry per checkpoint; one declarative
architecture graph per new architecture: layers, Join points, state groups
and commit rules, over a kernel vocabulary. One composer in the OS turns a
graph into Programs for any shape; no model has a composer of its own
(171, 399).

**Run-time extension (399).** An Image carries its graph and kernels, so a
model is loaded as data. A policy is loaded into a running Instance and
attached to its hooks; it runs between Steps and only writes tables.

**Kernels.** No kernel, stand-in or fusion is written by us (204, 205).
Variants are registered production kernels (Strata, ggml, cuBLAS, SGLang,
vLLM), used unchanged, each declaring bit-exact or a tolerance.

**Hardware mechanisms.** All are supported and wired into the runtime (169,
173, 265, 377): replayable GPU faults, GPU access counters, device semaphores
at every rendezvous, runlist priorities and compute preemption, large GPU
pages, several copy engines, the whole of VRAM mapped through the BAR with NVMe
peer-to-peer, and CPU waits on a memory address.

**Agent backbone, report-only.** An Op registry with one file per backend,
frozen real inputs per Op, Step replay of a recorded event log on a null GPU,
one compare table, and a ledger that keeps failures.

## 6. The scene and the key models

- **The scene (225):** a multi-model GPU host, serverless-style. At the same
  SLO, how many models one GPU holds, against vLLM's sleep mode, CRIU and fast
  loading.
- **Flash** runs against Strata on Strata's own algorithms and policies
  (`docs/algorithms.md`): its prefill Program, device plan, the PCIe-or-CPU
  choice for missed Experts, the adaptive tier, the draft policy and the
  prompt cache.
- **The 27B** runs against the better of vLLM and SGLang, starting from their
  MTP speculative decoding and their prefix cache for agent sessions.
- ModelOS then adds what only it has: one VRAM budget across models, copy
  engines beside compute, Commit-based checkpoints, fast park and wake.
- **Budget first (182).** Each scene gets a budget per phase from its strongest
  baseline and the hardware floor before code; the ceilings are in
  `docs/design-status.md` part 11.

## 7. Engineering form and how the work runs

- Adding a model and optimizing performance are easy (162). No unnecessary
  gate, check or refusal (157). What does not fit the design, and old code that
  misleads, is removed at once (293, 304). The code is organized as the best
  open-source projects are, with mature kernels and no confusion (371, 386).
  The form is `docs/engineering.md`.
- One system: one image, one source tree, one build, one test framework (105,
  106). One Workspace and one working tree, `/workspaces/repository`, with no
  other worktree or clone (143). No branch, stash or revert (321). Every step
  is committed and pushed on its own (141).
- The coordinator does the work itself, with no lanes (375).
- The order: the design matches the operator's words first, with nothing
  measured until it does (370); then the algorithms match the best framework's
  (387); then every number gets its receipt; optimization comes last (366).
  Every hour the coordinator reports the full current design and its gaps
  (370).
