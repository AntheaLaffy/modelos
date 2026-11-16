# ModelOS design

_Adopted by Claude on 2026-11-01 from the design lane's draft; open questions decided in Section 15. **Focus changed 2026-11-01 (quote 41): performance with a significant advantage over existing systems is the goal; isolation is not a current requirement.** (`docs/proposals/design-draft.md`, commit `c7d65a9`), with L1 hardware evidence of 2026-11-01 folded in. Only Claude edits this file and `docs/user-instruction.md` (quote 37); the numbered quotes there govern._

## Target OS (quotes 96 to 99, 2026-11-05)

This section states what the OS is. Where another section differs, this one wins; older sections describe the path here. The system design comes first and scenes come after it (quote 98). Earlier results, including the tie with Linux, were measured on Linux minus user mode and do not test this design.

**The idea (quote 101).** How a model runs, in training or inference, has units of abstraction that differ from processes and pages: work is a Request or Job moving through Steps, memory is tensors, KV blocks and experts, and lifetime is a model's. The OS is built around those units (quotes 8, 9, 10). They are not fixed or immutable. The OS changes batches, Step graphs, placement, what each core does and which models are resident according to load, and it does so without taking the form of processes, threads, pages or files. ModelOS boots directly (quote 108): the firmware or bootloader loads the ModelOS image and jumps into it, and no Linux runs before or beside it. From the Linux source it keeps only early boot code compiled into ModelOS: the x86 boot protocol header, the decompressor, E820 and ACPI discovery, and starting the other cores, about 10 KB in the CPU image. Quote 24 sets what counts: ring 0 and no process or virtual-memory abstraction. Ordinary Linux with CUDA appears only on the build machine, once per model, to capture production kernels. The service runs in ring 0 with no traditional process or virtual-memory abstraction (quote 24). This is not only a GPU OS: every device that takes part in inference runs under one mechanism (quotes 5, 47, 66, 98).

| Traditional abstraction | ModelOS | Today (`hw/eval-image`, text by symbol size, LTO, so approximate) |
|---|---|---|
| Process, thread | **Request** (in training, **Job**) is the unit of admission, scheduling, memory and cancellation (quote 10). **Step** is one round over a batch. Cores run Ops, and the owner can change what each core does between Steps. No threads, no context switch | User processes, exec and syscalls gone. `task_struct`, `copy_process`, kthreads and `pick_next_task_fair` remain |
| CPU scheduler | At each Step the owner decides from load which Requests enter, how they are chunked, and which core or device runs each part | Linux scheduler remains; about 0.05 MiB |
| Virtual memory, pages, allocators | **Model objects**: tensors, KV blocks, experts, gradients, programs. The OS allocates them, moves them between VRAM, RAM and disk according to load, and frees them with their Request, Step or model. No pages as an abstraction. Faults are a mechanism the OS may use on its model objects: a GPU or CPU fault on an unplaced object enters the placement path, and GPU access counters can feed it (quote 169). The CPU has one direct map; the OS writes GPU page tables as placement changes | VMAs gone; demand loading is per model object. Buddy, SLUB and `vmap` remain, about 0.08 MiB. RM allocates and maps GPU memory |
| File | Every model object has a current location: VRAM, RAM or disk extents. Moves are DMA Ops through polled queues | VFS, block and procfs gone. QEMU's loader places the Image at reserved addresses. The offload path has a thin virtio-blk reader |
| Socket, softirq, TCP/IP | A Request has a stream. An existing small TCP stack runs inside the owner's loop on a polled NIC ring | Linux TCP, softirq, sockets and virtio-net remain, about 0.39 MiB |
| Interrupts, timers, RCU, workqueues | Polled completion words and rings, the TSC for time, one wake path for idle | All remain, about 0.06 MiB |
| GPU driver (RM) | Bring-up is captured at fixed physical addresses and replayed at boot. After that: channels and doorbells directly, VRAM and GPU page tables managed by the OS at run time, a message to GSP only where the hardware requires one | RM about 3.16 MiB. It takes 0.26 to 3.02 s at boot and allocates through RM calls, with no RM messages per token. L2 measured none in a 24-request window |
| libcuda, Python, engine | **The OS programs the GPU itself** (quote 109). It loads compiled kernels, builds their launch descriptors and push buffers, maps memory through its own page tables, fences with semaphores and moves data with the copy engine. A Step's GPU part is composed at run time from these launches, for any shape. Kernels are not hand-written (quote 61): open ones, such as Triton, CUTLASS and the engines' own CUDA sources, are compiled to cubins; closed ones, such as cuBLAS, are used as binaries with calling conventions learnt from capture. Capturing a production engine is how we learn the hardware's behaviour and check our control against it. Captured programs also stay a supported run-time path (quote 137): where a qualified captured program exists for a Step's shape, the owner can replay it, and otherwise it composes the Step from native launches. Both paths live in the one image and pass the same gates. Others write new programs against this interface. HTTP and tokenizer run in the owner's loop | libcuda and Python gone. The native Step serves every shape and runs within about 6% of the captured programs on the closed-loop shapes (180.2 against 170.0 ms at 128/128 B1, 2.29 against 2.28 ms at 64/1) |
| GSP | **Stays.** It is firmware on the card and the GPU does not run without it. We only speak to it through its queues during bring-up. It is not on the data path | Same |

**Objects.** An **Image** is what a model starts from: programs, CPU kernels, weights, tokenizer and an initial placement. An **Instance** is a running model. Its placement, programs in use, cores and, in training, its weights change while it runs, and it can be saved back as a new Image. A **Request** holds its slots, budget and stream. A **Job** is the same for training: forward, backward and optimizer Steps, with gradients living for a Step (quote 9). A **Step** is built by the owner each round from the current batch, routing and placement, as a graph of **Ops**: GPU kernel launches, CPU kernel over a row range, data move between tiers, network frames.

**What changes with load.** Batch membership and chunking, every Step. The graph itself, since expert routing depends on the data and work moves between CPU and GPU as their queues grow. Placement: hot experts and KV move up, cold ones move down, and models become resident or parked. How many cores do what, down to sleeping when idle. Which kernels run, with what grid and arguments, for each shape. None of this creates a process, takes a page fault or wakes a thread: it is Ops the owner posts between Steps.

**How it runs.** Every device has the same two calls, post an Op and poll for completion. The owner core loops: poll the NIC ring, then TCP, HTTP, tokenize and admit; build the next Steps from load, poll completion words and advance them, ringing the GPU doorbell, posting moves and handing CPU kernels to workers; when a Step ends, detokenize and send. Worker cores spin on descriptor rings and run CPU kernels with the FPU left on. Nothing else runs. Activating a model is itself a Step of disk and DMA Ops. Small model, offload and many models are the same engine with different graphs; unified memory later changes the Ops, not the design.

**One system (quotes 105 and 106).** There is one ModelOS: one image, one source tree (the Linux fork that holds the early boot code and our kernel code), one build, one test framework. A feature lands on that system or not at all. No separate images, kernel profiles, transports, runners or test harnesses continue in parallel; the CPU-only test boot is the same image without a GPU. Superseded variants are deleted; Git history keeps them (quotes 293, 304). Every step is committed and pushed on its own, at once (quote 141), with no check before the push (quote 142); the tree need not compile while the runtime is rewritten (quote 305), and a breaking commit is fixed by a forward commit, never a revert (quotes 288, 321). No lane holds local commits or ends a turn with unpushed work. The engineering form, how a model is added, how performance is optimized and the forbidden practices are in `docs/engineering.md` (quote 162). There is one working tree, `/workspaces/repository` in the one Workspace, and no other worktrees or clones (quote 143); every lane works there and commits only the files it changed.

**Language (quote 268: "运行时核心是 Rust 尽可能 rust").** The runtime core is Rust wherever possible: the owner loop, Step engine, GPU control, memory and tiers, offload, policies, network and text. C stays only at the Linux early-boot interface and where a vendor ABI header requires it. Code carried from Linux unchanged, such as device drivers and early boot, may stay as it is, in C (quote 269: "如果是 linux 的原始代码比如说 driver 带过来的可以不改是吧? 但是不必要的抽象可拆掉"). The abstractions it brings that the design does not need are removed: processes, VFS and the page cache, sockets, the scheduler, kthreads, softirq and timers. The Rust rule covers the code we write. Python is for build-time tools, capture and evaluation, and never for the runtime. Each piece that lands rewrites its area in Rust and deletes the C it replaces.

**Conformance.** `kernel/conformance.py` reports, at each milestone, text by subsystem and whether the removed symbols are present, in `docs/conformance.md`. It reports and does not gate.

| Milestone | Done means | Removes |
|---|---|---|
| M1 | Small model: `step.rs`, post and poll, one owner loop with HTTP and tokenizer inside | Loopback, per-connection threads, `core_lock`, CPU blocked through a GPU step |
| M2 | Polled NIC and existing small TCP in the loop | `CONFIG_NET`, softirq for network, sockets, skb, virtio-net driver |
| M3 | GPU bring-up by replay; VRAM and GPU page tables managed by the OS at run time | `nv-kernel.o`, and with it most callers of the allocators, kthreads, timers and IRQs |
| M4 | Cores run Ops from boot and can change role, host memory as model objects, Image read from disk | Scheduler, kthreads, softirq, RCU, workqueues, timers, slab, buddy, QEMU's loader |
| M6 | The OS launches kernels itself: cubin loading, launch descriptors, push buffers, semaphores, copy engine. Qwen served with kernels launched for any batch size and prompt length | Fixed shape buckets as the only way to serve; captured programs stay as a second supported path (quote 137) |
| M5 | Offload and many models on the same engine: CPU and move Ops on worker cores and polled queues; placement and core roles change with load | The Strata kthread pool, `kernel_fpu_begin`, `serve/multi` as a separate tool |

If M3 is not ready for the freeze, RM stays as boot-time code that is never called after bring-up, and the paper says so. M6 comes right after the merge and before M5; until it lands, serving replays captured programs, and the paper says which. The other milestones do not wait for it. Scenes and final tables come after M5.

### The framework: Programs, data tables, tiers and policies (quotes 170 to 177)

Operator: "我们肯定是要有分层并且允许不同的调度 policy" (170); "怎样设计最好最通用? ...性能也要最好的? 不要过于 adhoc, 每个模型的适配代码也应该尽可能少" (171); "性能肯定要比 strate 好" (172); "有一些比如 pagefault 之类的或者别的硬件机制可以利用上的话可以考虑用上" (173); "直接去先实现对应的算法, 再考虑怎么做" (174); "几百倍肯定是架构问题" (175); "仔细思考, 然后改进设计" (177).

**What other systems teach** (source read 2026-11-09; survey in `docs/research/2026-11-framework-survey.md`).
- vLLM's scheduler has no prefill or decode phase: a request has tokens computed and tokens including speculation, which covers chunked prefill, prefix caches and speculation with one rule. A new model costs 350 to 950 lines.
- SGLang registers each operator with interchangeable backends, including agent-written ones. Paged Experts decides residency in a device kernel inside the graph, holds a K-slot LRU per layer and computes everything on the GPU. A new model costs 800 to 1300 lines.
- TensorRT-LLM splits admission in two: capacity decides who is active, micro-batch decides who runs now.
- Strata is the performance reference and 169.8k lines with 760 environment switches. Its GPU graph is static and all dynamism is data: plan tables, a device-readable residency table, flags. It fits a joint model of PCIe and DRAM contention online to split misses, and it has an explicit commit protocol for speculative state. A captured graph per token count and row layout forces two limits: one admission at a time and one proposal per slot. Qwen3.6 needs its own 5212-line engine path.
- Coding agents have shown strong results on isolated kernels with frozen real inputs, and weak translation to serving: 2.07x on a kernel gave 4.45% in serving on this model family. Attribution from unit to request decides whether their work pays.

**The framework, from the top.** Nothing here names a model.

1. **Requests are tokens catching up.** A Request has tokens computed and tokens including speculation. Prefill, decode, prefix reuse and speculation are one rule. Admission has two levels: capacity (who is active, with memory reserved) and rows (who runs in this Step).
2. **Program is the canonical GPU form.** A Program is a pushbuffer template with named patch points, one per architecture and shape class. Two producers make the same artifact: capture from a production engine, and composition from registered kernels (no fusion: quotes 204, 205). This unifies the two GPU paths (quote 137). A Program changes with load between Steps, by choosing or rebuilding one (quote 101). Inside a Step everything dynamic is data, because a routed model has 48 data-dependent decisions per pass at about a 140 us period, which rules out posting work per layer from the owner.
3. **A Step is a small descriptor:** row map, table pointers, table version. Rows are data, so any mix of Requests and speculative lengths runs on one Program. This is the part a captured CUDA graph cannot do cheaply.
4. **Join replaces Select.** `Join(group, keys, strategy, table)` works on all keys of all rows at once, as a database join does. Strategies: `resident` (no host rendezvous, decided on the device), `probe` (deduplicate, group by member; hits in VRAM, a share over PCIe, the rest on CPU workers; merge at router index), `scan` (stream a whole layer in id order behind compute, for large fan-out such as long prompts). A policy picks the strategy by selectivity and writes the split table; the mechanism only reads it.
5. **State has versions.** A Step writes shadow state and `Commit(n_keep)` is an Op generated from the group's declared rule: append, replay or snapshot. Verify windows, draft KV, recurrent state, prompt checkpoints and parking all use it.
6. **Memory.** Object groups are declared by the Image as data, with per-member offset and size and a format per execution variant; a `Move` may transform format. Tiers are VRAM, pinned RAM and disk. Costs include shared resources (DRAM, PCIe, NVMe) fitted online, because copies and CPU workers contend. `Move` is a batched Op overlapping compute, published at its fence. Reclamation uses fence epochs, with no per-member bookkeeping on the token path. One VRAM budget arbitrates between groups using each policy's marginal value. Each Instance also has its own budget of VRAM and RAM, which the owner enforces at admission and in `plan`, so one model cannot take memory from another (quote 186). Tenant isolation in this paper stops at that level. Park keeps a model's weights in pinned RAM while the RAM budget allows, the tier vLLM's sleep mode also keeps; dropping them to disk is a policy choice under RAM pressure (decided 2026-11-16 after `native-image-cycle-r4` reactivated 0.6B from disk in 9.95 s).
7. **Policies produce tables.** Hooks `fill`, `observe`, `plan`, `route`, `batch` run between Steps and write tables the mechanisms read; they run on no token path. Each Instance names its policies. `batch` returns a row and chunk plan.

**Per-model code.** One catalog entry per checkpoint. One declarative architecture graph per new architecture, 100 to 300 lines: layers, Join points, state groups and commit rules, over a kernel vocabulary. This replaces "one catalog entry per model", which holds only within a known architecture. The test is Qwen3.6-35B-A3B on this form, the case Strata needed a separate engine for.

**Kernels.** Variants are registered kernels: Op, format, shape class, backend, provenance and numeric contract. They come from production binaries (Strata, ggml, cuBLAS, SGLang, vLLM), used unchanged with calling conventions learnt from capture; no kernel, stand-in or fusion is written by us (quotes 204, 205, replacing the adaptation quote 61 allowed). A missing shape is captured from the engine that has it. Variants differ in rounding, so each declares bit-exact or a tolerance, and tools report it; it blocks nothing (quote 157).

**Hardware mechanisms (quotes 173 and 265: "这些都要支持").** All of them are supported, each with one probe first and then its use, behind the mechanisms above. Replayable faults suit groups with no CPU variant: KV first touch and N-gram rows. Routed Experts keep CPU-in-place, because a fault would stall the row, and router output already gives exact hotness. Access counters serve KV. Device semaphores replace spin kernels at every rendezvous. Also large GPU pages, several copy engines, full-VRAM BAR with NVMe peer-to-peer, runlist priorities and compute preemption, and CPU wait on a memory address. On the frozen KVM setup NVMe peer-to-peer cannot be exercised: g485's only physical NVMe is the host's own disk, the guest's model disks are QEMU devices backed by files, and QEMU's VFIO container refuses to map the GPU BAR for peer DMA (`-22`, checked 2026-11-16). The mechanism stays in the code; activation reads disk into pinned RAM and copies with the copy engine.

**Agent backbone, all report-only.** Op registry with one file per backend. Frozen real inputs per Op, so a candidate and baseline run paired in seconds. **Step replay:** the owner loop is deterministic given its completion events, so a recorded event log replays on a null GPU with a cost table; scheduling, batching and placement changes are then evaluated in CPU minutes, and the expected request-level gain of a kernel win is known before an agent spends tokens. One compare table. A ledger that keeps failures.

**Flash on this framework (quotes 174, 175).** Flash runs as a Model on the one Step engine. The Expert bank is resident across VRAM and RAM from activation. Prompts run through the prefill Program in chunks. Decode runs in draft-head windows checked by one pass over all layers.

**How this beats Strata.** Its numbers on this machine, on integer prompts with chat-prefix reuse (7.47 tokens accepted per window; the x86 chat prompt accepts about 2): 128/128 with 1 client reads the prompt in 184 to 209 ms (41% of the request, about 160 ms fixed per chunk) and generates 128 tokens in 264 to 299 ms; with 4 clients windows take 16.7 to 19 ms at 7.9 rows, 12.3 to 12.7 ms of it GPU wait.
- Parity first: its window, commit, draft and prefill graphs as captured Programs, with its plan tables and policies.
- Concurrency, the largest opening: batched admission and several proposals per slot through rows as data. Arithmetic on one run's logs gives 1.7 to 1.9 times at 4 clients before any kernel work.
- One stream: split the prefill chunk's fixed cost. A window's fixed GPU time is about 4.8 ms, of which about 2.45 ms is reading dense weights and the rest matches roughly 2000 dispatches, so use semaphores at rendezvous; launches stay as the producers' binaries issue them (quotes 204, 205).
- The OS owns memory and the device. Measured on 2026-11-11, the Expert pools are 23.98 GiB under ModelOS with Flash alone (`activation.json` of `core-flash-mtp-g156`) and 23.38 GiB under Strata, which keeps 1.41 GiB for its 4-slot batch. ModelOS holds 1750 MiB of tensors before any model loads, and Flash's other tensors take 6.84 GB. The 31.44 GiB a pure native owner has free is still far from the Expert pool, so VRAM is to be accounted object by object, and each object moved out of VRAM goes to the Expert pool (detour audit 2026-11-11 21). the Image lays out RAM directly in place of a 118 s pinning copy, HTTP runs in the owner loop in place of stdout to Python.
- Several models share the tiers under one budget, which Strata does not attempt.

**Budget first (quote 182).** Before code, each scene gets a budget per phase, from its strongest baseline and the hardware floor (bytes over measured read bandwidth, dispatches times dispatch cost). An architecture that cannot fit its budget on paper is changed on paper. For Flash at 128/128 with one client the budget is Strata's: prompt 184 to 209 ms, about 13.2 ms per 6-token window (about 2.2 ms per token). The floor inside a window is about 2.45 ms of dense-weight reads and at most 0.57 ms of Expert reads per row. On 2026-11-09 the Step engine ran 51.2 s to first token and 564 ms per token, one token per pass, with 8.67 GB of Experts read from disk. The windows, draft head, 512-token chunks, device-decided hits and full resident bank are what close that gap, and all of them are still to be connected.

**Order (superseded on 2026-11-14 by the Rust rewrite, quotes 292 and 293; the current order is in `docs/todo.md`).** (0) Restore the 11-05 ring-0 Flash path on the Step engine, which reached 33.7 tok/s and first token 0.846 s before the merge archived it. (1) Captured window, commit, draft and prefill Programs with row count and window length as patch points, and the resident bank; compare with Strata. (2) Flash as a Model on the Step engine, old path deleted. (3) Semaphores at rendezvous, and the all-hit case with no host. (4) Rows as data, Commit, batched prefill. (5) Join strategies, shared-resource costs, the VRAM budget, policies. (6) Architecture graph and catalog; Qwen3.6-35B-A3B. The agent backbone is built alongside from step 1, Step replay first.

## 0. Performance focus (quote 41, 2026-11-01)

The operator's current goal: **the best performance, with a significant
advantage over existing systems**. Isolation is not a current requirement
([Q41]); the C3 isolation work continues only where it does not block
performance, and the first threat-model contract (D4) is relaxed to "one trusted
tenant" until the operator says otherwise.

What is being measured. Comparison systems are the strongest realistic
alternatives on the same hardware and workload: vLLM/SGLang/TensorRT-LLM with
their own best tuning; a megakernel backend on Linux (Mirage MPK or the chosen
mature backend); and, for the OS-level claim, Linux plus the same ModelOS core
and the same compiled kernels. The performance target is at least 2x SGLang on the
same hardware and workload (quote 56), and a "significant advantage" still means at
least 1.3x the strongest alternative at that shape, because vLLM already reaches
3.38x SGLang at B64. Each needs a clear explanation of where the time went; the
primary metric is SLO-constrained goodput for serving and step time for
training, with P50/P99 latency and tokens/J reported.

Where the advantage can come from (each is a lane's experiment):

Execution-engine choice (quote 48): the OS claim must not be carried by the
quality of our own kernel. The optimization baseline is **SGLang 0.5.23's production
kernels** (Triton attention, cuBLAS GEMM/GEMV and its fused helpers under CUDA
Graph; quote 57): they reach 757/2339/6965 tok/s at 128/128 B1/B4/B16, while
hand-extended DPS reaches 622/1160/1300 and our hand-written tensor prefill takes
572 ms at 1024 tokens against SGLang's 11.7 ms first token. Optimization happens on
stock Linux at SGLang's HTTP boundary and ports to ModelOS only after it wins. The
public AlpinDale FP32 body (1.12 ms/step) stayed as the B1 decode candidate, and DPS
as a control, until plan version 2 dropped both. No kernel is written from scratch. cuBLAS is closed source, so it is
extracted at build time on the user's machine and never committed. Every comparison reports which engine ran, and
the OS contribution is measured with the same engine on both sides.

- **Execution:** load-time specialization, fewer and longer-lived kernels,
  fusing the decode loop and sampling, and removing per-step host entry (L1
  replay + a persistent kernel, already shows 320/320 tokens matching).
  The launch mechanism itself is an experiment: persistent kernel, CUDA
  Graph (host-created, then replayed through RM), device-side graph
  launch, and persistent kernel plus graph *(quote 45)*. Everything else
  that is standard today must also run: flash-attention-style kernels,
  fused GEMMs, tensor cores, paged KV, multi-stream — they are cubins and
  RM calls, so the test is whether the replay covers them.
- **Scheduling and batching:** batching and token scheduling decided on model
  objects with no second scheduler, dynamic shape handling compiled per shape
  class, per-request KV placement chosen by the OS.
- **Memory and transfer:** bounding what moves per token, keeping weights and
  KV in the fastest tier, and on unified memory removing copies and
  double-buffering that the OS can prove unnecessary.
- **Training:** mixed inference plus background LoRA protected only by
  performance targets, not by isolation.

### Where a win can come from, and what counts as an OS win (quote 46)

Every performance number is reported as a decomposition along the whole path,
not only "GPU kernel time": (1) kernel work (the arithmetic itself), (2)
memory copies (weights, KV, staging, PCIe, and on unified memory the copies
that a different placement removes), (3) launch and submission overhead, (4)
scheduling and batching decisions, (5) the request path itself (TCP, protocol,
tokenization boundary), (6) allocation and page faults. Each contribution is
attributed to a layer, and the OS-level contribution is claimed only for what
a tuned-Linux baseline with the same kernels and the same engine cannot match.

Two consequences:

- Faster kernels and fusion are expected to be most of any win on a small
  model. That is fine for "best performance", but the paper's OS claim needs
  the ablation: same kernels, same engine, Linux vs ModelOS. A win that
  survives only as the kernel (that is, is reproducible inside vLLM by
  swapping the kernel) is reported as a kernel win, not an OS win.
- Model sizes above the GPU's memory force placement choices: which layers,
  KV blocks or experts live in host RAM, what is moved and when, and who owns
  the staging buffers. This is the strongest OS-level scene because the cost
  is dominated by copies, placement and scheduling rather than by arithmetic:
  a 70B-class model on one 32 GB GPU, a model that only fits with CPU offload,
  or a unified-memory machine where the same bytes are addressable but not
  equally fast. A tuned-Linux baseline must do its best (pinned staging,
  cudaMemcpyAsync, prefetch, CPU compute for some layers), so the win is the
  OS's placement and ownership policy, not the presence of a copy.
- Workloads matter. Decode-heavy small models are the hardest case for OS
  structure because the GPU is busy almost all the time. OS structure should
  pay most where the request path, copies, scheduling and the arrival of work
  dominate: large prompt with a few output tokens (prefill-heavy, for example
  64 input / 1 output), many small concurrent requests, mixed
  prefill/decode, and background training. These are the workloads the
  evaluation must include to test the OS claim; the shape is an experiment
  parameter, not a single fixed benchmark.

Anything that costs measurable performance for isolation, portability or
elegance is suspect under this focus and must be justified by a measured
benefit. The perf lane produces the measurement matrix; Claude decides which
mechanism each lane implements.

### The one serving configuration (quote 63)

Model: Qwen3-0.6B at BF16. Kernels: SGLang 0.5.23's production kernels with the accepted
tuning from the engine work. Delivery: the capture-restore image from `modelos image build`,
restored at the original GPU VAs. OS: ModelOS, CPL 0, `mm=none`, no libcuda. "ModelOS" and
"tuned" are not alternatives: one names the OS, the other the kernels. Stock SGLang on stock
Linux is the comparison baseline, and stock Linux is where kernels are developed. The
hand-composed provider, the AlpinDale hybrid and DPS are controls. It now runs behind TCP.

At one boundary (the same client over HTTP/SSE on TCP, tokenization included,
[table](gpu-serve/status.md)), with resident launch plans (`5c1c1b6`), ModelOS against stock SGLang is
1.05x, 1.23x, 1.39x, 1.03x and 1.04x at 128/128 B1, B4, B16, B32 and B64, and 5.01x, 2.41x and 1.49x at
64/1, 512/1 and 1024/1. Against the same kernels and Rust service on stock Linux it is 1.00x, 1.00x, 1.00x,
1.00x and 0.99x, and 1.07x, 0.99x and 1.01x, with the Linux column reused and not freshly measured. So what
is gained over stock SGLang comes from the kernels and the service, and Linux keeps it. ModelOS is now level
with this control and has no OS advantage yet. No matched shape reaches 2x on decode. The next step is
changes Linux cannot make.

The earlier launch deficit of 0.119, 0.128 and 0.136 ms/step at B4, B16 and B64 is gone: resident plans
cost 0.0037, 0.0037 and 0.0070 ms/step, and throughput came up to the control with it. Removing every
CPU cost from the Linux step gives at most 1.015x, 1.019x, 1.033x and 1.050x at B1, B4, B16 and B64, so
a real OS result would have to reduce GPU time. That was tried and it does not move (quote 74, `8e3ab01`):
with identical kernels the common backend clock reads 1.5913 / 1.5917 ms/step at B16 and 2.6465 / 2.6493 at
B64, and largest pages, reverse allocation, pitch kind, compression, WFI preemption with a 100 ms timeslice,
and the ring-0 gateway and tokenizer leave B64 between 22.9k and 23.2k tok/s against 23.1k on Linux. Warm
decode on these knobs does not move, and Linux minus user mode does not win there, but decode is not closed (quote 86). GPU time above the
read floor at 1704.9 GB/s is 0.64 to 0.67 ms/step from B1 to B16 and 1.09 at B64, 39% to 48% of the step, against 1% to 6% outside the GPU. That
last range is the Rust service at 128/128 in closed loop only (quote 88). SGLang's CPU stack leaves its decode step unchanged, because it overlaps
(1.274 against 1.287 ms native at B1), but costs about 15 ms per request; outside prefill is 46% to 87% of a short request on SGLang and 19% to 37% on
the Rust service. Under open-loop load SGLang is unmeasured. libcuda costs 0.003 to 0.004 ms/step on the CPU in graph mode; its GPU-side work, which
ModelOS copies unchanged, is uncounted and may sit inside the gap. That is the largest gap, nearly constant across batch size, so it looks like a per-step fixed cost and not data-dependent, and it is unexplained.
The `gpu` lane finds out why and optimizes the captured program: cache maintenance in QMDs, fewer and longer kernels, overlap, read order,
Mirage. Reaching the operator's 2x needs about 1.8x on GPU time. Other axes are tail latency and goodput under an
SLO, cold start, and the offload scene, where time outside the GPU is larger.

Cold start to the first token over text HTTP (128/1, three fresh guests, [table](gpu-serve/COLD.md)) is 10.13 s
on ModelOS, 37.75 s on the Linux Rust control and 64.06 s on stock SGLang. Native restores an ahead-of-time
capture and Linux rebuilds graphs, so the fair control is Linux restoring a checkpoint: public `cuda-checkpoint` with
CRIU on the live control takes 22.03 s ([table](gpu-serve/CHECKPOINT.md)), against 9.88 s for ModelOS after RM
startup work, 2.2x. Both include QEMU, 3.94 s of the ModelOS total, which a bare-metal ModelOS would not pay. The
two restore different representations, so this is the strongest OS candidate so far, not yet an isolated OS result.
**Prior art changes the claim** ([audit](research/2026-11-closest-work.md)). GPUReplay (ASPLOS 2022) already records with the full
stack, removes it and replays with new inputs in kernel and bare-metal variants, for startup and memory; on integrated GPUs,
with synchronous single jobs and a fixed job sequence, and it names discrete GPUs as future work. Gdev (ATC 2012) ran a
kernel-space NVIDIA runtime, tinygrad's PCI backend and libmc drive NVIDIA GPUs without libcuda from user space, and a 2026
preprint captures closed-driver command streams. So capture-and-remove and no-libcuda are not new in themselves. What can be
new: a modern production engine on a discrete GPU with GSP, with asynchronous multi-stream graphs, autoregressive feedback,
batch buckets, continuous admission, hybrid CPU and GPU execution and dynamic resource ownership, measured against raw
user-space drivers, checkpoint and sleep controls. Modal (5 s against 45 s) and vLLM sleep level 2 (0.85 s, same model on an
A100) also mean the Linux startup baseline is stronger than the 22.03 s control, so the cold-start gap is not settled.

Capacity (`d700874`, 32768 MiB, RM initialized, before the first model allocation): ModelOS has 30.99 GiB, lean stock Linux
1.08 GiB less, and allocatable VRAM is equal at 32202.06 MiB, so Linux's refusal at 27.69 GiB may be a configuration
limit. First ModelOS offload numbers: 2.445 and 2.467 tok/s at 128/128 C1 and C4, about 98% below Linux, serial with no MTP.

**Layer costs so far, not a thesis (quote 86).** The engine's Python scheduling costs 0.78 to 1.23 ms/step against 0.005 to 0.016 in Rust on
Linux; graph rebuild costs tens of seconds at startup; the kernel costs nothing measurable on warm decode; removing it has so far made
idle-to-first-token worse, 21.30 against 3.53 ms. A thesis drawn from these was withdrawn as premature: optimization comes first, and the
story follows what it reaches. Running the stack once as a compiler is the means of migration (quote 61), not the point of the work.

**The tie does not test a different OS (quote 84).** ModelOS today is Linux minus user mode: the same scheduler, softirq, kernel TCP, slab
and RM (section 5). In the default service the HTTP, tokenizer and detokenizer run in a gateway outside the guest on both sides, and
guests sat behind QEMU user networking until plan version 2 moved them to tap and vhost-net; the ring-0 trial still has a loopback hop to the Rust objects. So the M/L tie shows that
removing user mode alone gains nothing, and says nothing about a design that differs. The design therefore changes toward: one owner
running a request to completion on a core, with no thread handoff or loopback; the OS owning each GPU step, with more captured buckets
where padding costs; memory as model objects that move with load; and lifecycle first, with parked Images at no idle cost. Each is
measured against Linux given as much of the same design as user space allows. GPUReplay is a replay mechanism with no requests,
scheduling, memory management, networking or lifecycle (quote 85), so what prior art takes away is the capture mechanism, not the OS design.

**As built, and where the design should help (quote 95; expectations, not results).** None of that change is built yet. `--native-text-gateway` needs the
threaded transport and excludes `--owner-tcp`, so in-guest HTTP still reaches the Rust objects over loopback TCP, through 64 HTTP workers, a transport thread and a
mutex. `Engine::run_batch` is synchronous and the CPU polls completion over BAR through the whole step. `Instance` has no retained or restoring state, and `serve/multi` sits
outside it. The generic engine has captured prefill shapes only and no prefix operation. A decode step is 1.363 ms at B1: 0.699 is the DRAM read floor, about 0.43 is 324 dispatches at
1.326 µs each, measured on Linux at B16, and about 0.23 is the rest. So warm decode has a physical bound of about 2.0x, 2.3x, 2.5x and 1.9x over stock SGLang at B1, B4, B16 and B64 at zero excess, fusing every
dispatch would give at most about 1.55x at B1 and 1.9x at B16. The first fusion recovered 56% of the linear estimate (28 launches, 0.02068 ms, 1.39% at B16), cuBLAS is closed source, and source fusion stays available to Linux, so decode alone is unlikely to reach 2x. Padding is cheap below B16, since B4 to B16 adds 8% to a step, so extra buckets replace exact batch.
In order of expected payoff: (1) many models where most are idle, since on Linux a model's unit of lifetime is a process and a CUDA context, while here it is an Image: parked cost, how many can park, activation and
cold start; (2) complete requests under load and short requests, with one asynchronous owner that uses the GPU's step time for HTTP, tokenizing and TCP; (3) whole-program work on the captured stream; (4) host
CPU and RAM per GPU; (5) offload, where 2.4 MB of disk per request means the storage path will not decide it, and the realistic results are parity and the capacity question. Quote 98 puts all of these after the design exists.

**The claim to show (quote 84): adding abstractions on top of an unchanged OS and vendor stack is hard.** For each capability, build or
cite the best on-top version and record what it needed, what it still pays and what stopped it, and which part would have to change:
closed libcuda, driver ABI, kernel, or process lifetime. tinygrad's user-space driver is not a counterexample to this, since it
discards the vendor stack; it only questions whether ring 0 is required. Counterexamples where on top was easy, such as Prism, are reported.

**The setup, baselines, boundary, paper outline and work order are now fixed in [the plan](osdi/plan.md) (quote 92); where this section differs, the plan governs.**

**Baselines and what counts (quote 88).** Target: stock SGLang 0.5.23 at the one boundary, with the graph limit raised at B64 because its default is 3x
slower there and stock can use the same setting; vLLM and TensorRT-LLM to be added. The comparison is of complete requests, and results lead with these
production systems (quote 90). The same kernels and Rust service on Linux is our own construction and already contains much of the project's work, so it is an
attribution column at milestones and not what users run. That the service runs unchanged on Linux also means it uses nothing only ModelOS has and cannot
show what ModelOS adds, so the server built next assumes ModelOS and need not port. A result counts as a contribution
when it is measured end to end against the best production baseline, follows from a design reason that can be stated, and holds beyond one model and shape.
A rewrite counts as our system (quote 97), and what Rust gained is not separated from what the OS gained.

**How to show necessity (quote 82).** The measured ablation in this paragraph is no longer required work (quote 97); the argument is by construction, from what the target OS removed. "Impossible on Linux" is probably not provable: tinygrad's PCI backend drives NVIDIA GPUs from
user space. So measure attribution. One Image on four layers: Linux with libcuda; Linux without libcuda through RM ioctls; the
same, tuned with isolated cores and pinned huge pages; ModelOS. The first gap is what going below libcuda buys, and only the last
is an OS result. Then state, per benefit, what Linux would have to change and whether that is closed code, a driver ABI or
process lifetime, and show by construction that production serving needs no process, virtual-memory or libcuda abstraction.
All numbers so far come from a KVM guest on a Linux host, which a reviewer will raise; bare metal is an open item.

**Paper priorities (quote 76).** In order: the offload scene on ModelOS at the one boundary; capacity, since Strata on
Linux rejects UD-Q3_K_XL at 32 GiB by 1.71 GiB and an OS with no user mode may have that memory to give; the same Image
restored from user space on stock Linux without libcuda, which is the control that isolates the OS for cold start; vLLM and
TensorRT-LLM at the one boundary; capture generality across engines and model sizes; and multi-model activation from
disk and RAM, with a workload that exceeds VRAM (quote 77). Warm decode tuning, more ring-0 trials and kernel handoff
are not priorities. Other scenes under test (quote 79): what a parked model costs while idle and how many fit; short requests
at a high rate, where the share outside the GPU is largest; and sharing KV through GPU page tables as a fork of a
conversation, which needs a privilege only the OS has. Unified memory on DGX Spark is a later scene.

Open-loop tails ([table](gpu-serve/TAILS.md)) show ModelOS ahead on
TTFT P50 by 2 to 3 ms and on SLO goodput by 3% to 9%, but that table has about 100 exact mismatches per side
in 72,302 requests and is not qualified.

The earlier decode-only and ID-boundary numbers are superseded for comparison.

The second scene (quotes 64-65) is a large MoE, Qwen3.8-Flash-Next (`qwen4_exp`, 48 layers, 512
experts, top-10 routing, 125B main parameters, 6B active, about 51 GB of FP8 n-gram tables), with
VRAM, RAM and disk tiers inside 32 GiB RAM and 32 GiB VRAM, on ModelOS. Capacity is the limit there,
so it is where the OS's knowledge of model objects has the best chance to matter: the Image holds
the tier map and the Instance owns residency, routing-driven prefetch and eviction. The baseline
is Strata, the fleet's existing `local-small` engine, which already keeps hot experts in RAM and
VRAM and the rest on the file tier: 156.6 serial and 128.0 parallel aggregate tok/s at 60.9 GiB RAM
on g485 ([runbook](https://github.com/agent-sight/server-manage/blob/main/docs/runbooks/strata-nvfp4-rtx5090.md)).
At 32 GiB RAM its default placement leaves 23.6 to 28 GiB of its roughly 63 GiB of NVFP4 experts on the
file tier and reads 30 to 34 GB per request: 1.14 to 1.40 aggregate tok/s and 27.7 to 34.9 s TTFT at
2048/16, concurrency 4, over HTTP/SSE with tokenization. That records the default and is not the target.
The target placement (quotes 53 and 73) keeps routed experts in VRAM and RAM and leaves disk to cold
n-gram rows. NVFP4 does not fit that in 32 + 32 GiB, so it needs lower-bit experts, 3-bit and then 2-bit.
On stock Linux at that boundary, public mixed IQ3_S meets this inside 32 GiB RAM (`56eb59a`), with
23.38 GiB of experts in VRAM, 23.89 GiB in RAM and none on file: 8.79 tok/s and 5.05 s TTFT at 2048/16,
concurrency 4, and 120.8 and 179.1 tok/s with 0.25 and 0.65 s TTFT at 128/128, concurrency 1 and 4. Integer
QA scores 12/12 like BF16 on an easy set. Resident NVFP4 at 52 GiB is slower, 83.9 and 127.2 tok/s at
128/128, though the two packs differ in dense and PLE formats too. IQ3_S at 32 GiB is the baseline ModelOS
has to beat in this scene. Open: dynamic expert routing does not fit a static captured stream directly, expert
compute is not blocked by the lack of user mode, because ModelOS's CPU service already runs
Qwen in ring 0 with AVX2 inside `kernel_fpu_begin()` sections, so the question is how Strata's CPU
workers and placement logic move there; and a disk path without the page cache.

The third scene (quote 71) is several models sharing one GPU, where together they exceed VRAM and
a request for any of them may arrive. It uses the same Image and Instance objects and the same
residency machinery as the second scene, so no scene gets a mechanism of its own. Prior work runs in
user space on stock Linux: Aegaeon (SOSP '25) schedules at token granularity with sub-second switches
and up to seven models per GPU, Prism reports 0.7 to 1.5 s activation through CUDA's virtual memory
APIs, and vLLM sleep mode wakes in about 0.1 to 0.8 s. Much of their cost is engine reinitialization,
allocator fragmentation and slow weight loading, which capture-restore does not have. A scheduling
policy runs on Linux just as well, so only the switch cost can count as an OS result. Measured with two
Images in separate GPU address spaces ([table](../serve/multi/README.md), `1a45ebf`), the result is
negative. Between resident models the first decode token takes 1.338 and 0.685 ms on ModelOS against
1.345 and 0.707 ms on Linux, 1.006x and 1.032x, both excluding prefill, tokenization and TCP. From RAM,
ModelOS takes 205 and 98 ms to rematerialize through its CPU restore path, while vLLM sleep mode wakes to
first token in 45 and 23 ms including tokenization, prefill and loopback TCP. Those two boundaries differ,
but vLLM's is wider and it is still faster. That stop was premature (quote 77): the 10x rule fired on the resident
tier, where no difference was expected, and the RAM number predates the DMA path. The case most likely to differ is
still unmeasured: activating a model from disk on a running system, where ModelOS pays disk read, DMA and restore but
no boot, RM or engine setup, against a fresh Linux process and context (25.01 s for the Rust control in the cold table),
CUDA/CRIU restore, and vLLM. RAM and disk tiers, a larger model and a workload that exceeds VRAM come next.

All three scenes are compared at one boundary (quotes 69-70): the same client over HTTP/SSE on TCP,
tokenization included. Network and storage savings that DPDK, SPDK, io_uring or GPUDirect Storage reach
on stock Linux do not count as OS results (quote 59), and the Linux control uses them where they already
work. What can count is what those paths cannot do without kernel changes: receive to doorbell on one
ring-0 core, and placement that joins disk DMA, GPU page tables and routing.

### OSDI-level work (quote 57)

The kernel target above is one half of the project. The other half is the OS
contribution: Model Image, Instance and Request as the real resource boundary
(section 4, milestone M1), and the decisions the OS can make because of them, such as
joint prefill/decode scheduling, KV placement and prefix sharing, and weight tiering
under memory pressure. These are measured with identical kernels against a tuned
Linux control (C1), and a negative result is reported as one. Results so far: cold start
to first token 7.846 s against 10.918 s for a same-cubin C loader on Linux (one sample), and
Linux's warm restart is 0.405 s; a mixed-SLO policy gains equally on both; in the best warm
Flash-Next placement disk reads are zero, so faster NVMe alone adds nothing there. Since every OS pair so
far differs by under 1%, the value has to come from these decisions, not from removing
overhead. Verification runs at milestones, not per experiment.

**Three baselines (quote 59).** Target: stock SGLang 0.5.23 at BF16 on stock Linux and
the NVIDIA 615.78.08 driver, same RTX 5090, HTTP boundary (754.9/2393.6/7159.6 tok/s at
128/128 B1/B4/B16). Kernel starting point: SGLang's production kernels. OS control: the
same kernels on stock Linux, the stock driver and libcuda, tuned as hard as user space
allows. An OS result is a gain that control cannot reach, because it needs the GPU page
tables and physical placement, QMD and pushbuffer contents, the RM and GSP paths, DMA and
NVMe queues without the page cache, or state surviving a kernel change. Policies a user
space server can adopt do not count. Since "Linux could be patched too" is the expected
objection, each result also states what such a patch would change across the kernel, the
closed libcuda and GSP-RM, and why it does not fit the process model.

**Optimization parity (quote 60).** The ModelOS service must have every optimization the
production stack uses, whether or not it is an OS result: CUDA Graph's hardware behaviour,
obtained by recording what stock CUDA submits; graphs per batch-size bucket; continuous
batching; the prefix cache; batched and chunked prefill at all lengths; and the accepted
kernel selection. The production path over TCP now reaches 784.74 tok/s at 128/128 B1 (SGLang 754.9),
2344 at B4 (2393.6), 7334.50 at B16 (7159.6, `7d1971c`) and 388.53 at 64/1 (145.0 in the
ledger, up to 179.5 in other runs),
with the full SGLang client, BF16 and exact SGLang tokens (`f022653`). At B1 the decode step
went from 2.849 to 1.280 ms mostly by moving launch plans and operand metadata into VRAM,
then a single root submission with dependent execution and no wait-for-idle; stock CUDA
Graph takes 1.2565 ms. The 64/1 lead is 2.57 ms against SGLang's roughly 6 ms, of which only
1.64 ms is prefill, so it is mainly SGLang's surrounding path. A minimal C server on stock
Linux may recover much of it, so it is not an OS result until that control is run. Continuous
batching over HTTP works at B4 by recomputing residents' immutable prefixes (`5ea6c2d`).
Still missing: other prefill lengths and the prefix cache beyond 3-token frames. Parity comes first, then the 2x table.

**Migration by capture and restore (quote 61).** Kernels are not ported one by one. The
unmodified production engine runs once on Linux as the compiler, and the build captures,
below libcuda, its GPU VA layout, memory contents including GPU code, the setup method
stream and the exact submission for each graph and eager sequence per batch bucket and
chunk size. ModelOS restores this at the same GPU virtual addresses and its hot path fills
input slots and rings the doorbell. Bytes are copied, never reconstructed; the input and
output contract comes from diffing two captures, with a thin per-engine adapter for layout
such as the KV block table. This is what a Model Image is. Every production optimization
then arrives by recapture, and the same stream can run on both Linux and ModelOS for the OS
control. The stream is also one whole program the OS can optimize, which libcuda hides. First result (`9bb4b0a`, `72c4677`): 191
memory objects restored at all 167 original GPU VAs and 57 RM objects recreated, then copied
setup, GPFIFO, pushbuffer and parameter bytes give 508 native B1 tokens equal to SGLang at
1.2870 ms per decode step, without TCP and using a stock prefill snapshot. The hand
composition in `serve/kernels/` stays as the fallback. The generic image now also gives
2470 tok/s at B4 (1.619 ms per step, 2032/2032 tokens) and 7607 at B16 (2.103 ms, 8128/8128)
without TCP, plus the 64-token production prefill at 1.741 ms (`234703e`, `acccfad`). Unproven:
longer prefill buckets and running behind TCP.

## 1. Summary

ModelOS is a model-specialized operating system constructed from Linux source.
The service executes in one privileged address space. Its scheduling,
accounting, memory ownership and lifecycle are expressed as Model Instances,
Requests and training Jobs, rather than user processes. It removes the
user/kernel service boundary and traditional process virtual-memory services;
it retains or replaces hardware mechanisms according to actual callers
([Q9], [Q10], [Q11], [Q13], [Q15], [Q24], [Q26]).

The target runtime consists of a Rust core, load-time-compiled GPU code from a
mature backend, and a specialized device-control path. vLLM is a comparison
system, not a runtime dependency; GPUOS is prior art, not the selected backend
([Q14], [Q21], [Q26]). The existing C CPU service is a functional prototype,
not completion of the Rust/GPU architecture.

The GPU paths investigate symbolic replay at the RM API boundary (L1), at the
GSP/RM hardware boundary (L2), and Linux preparation followed by kexec (K).
These implement the experiments requested in [Q32]–[Q35]; none is yet an
accepted production GPU backend. After entry into the ModelOS kernel, no
guest user program runs ([Q25], [Q26]). Linux userspace used by the builder,
recorder, external gateway or K preparation stage is outside that boundary.

Three claims remain to establish: **C1**, model-aware ownership improves
machine resource use at a fixed serving SLO; **C2**, model state has a lifetime
independent of the execution component and kernel; **C3**, load-time checks and
runtime ownership isolate request state in one privileged address space.
Faster GPU kernels, a small boot image, retained RAM and Rust code alone do
not establish these claims. The [research survey](research/README.md)
provides the evidence and attribution limits behind this distinction.

## 2. Goals, measurable targets and non-goals

### 2.1 Proposed acceptance targets

Architectural constraints in this table follow the cited quotations. Other
numbers are **proposed initial acceptance targets for review**, not measured
results, operator-supplied SLOs or limits on how implementation lanes work.
They define falsifiable goals in place of the current draft's `X%`/`Y%`
placeholders. The test lane's [test plan](test-plan.md) owns executable
protocols and result records ([Q36]). The plan and harness are published at the
evidence snapshot; fresh consolidated CPU acceptance results are not yet
published. No new test result is implied by a documented runner.

| Goal | Target and measurement boundary | Direction / status |
| --- | --- | --- |
| Kernel-only service | Zero guest user executables after ModelOS entry, zero service tasks with a user `mm`, no syscall/exec/user-return interface in the selected image, and no libcuda dependency. Source, ELF and runtime evidence must identify the image tested. | [Q11], [Q15], [Q24]–[Q26]. Boot and CPU-service evidence exist; GPU service acceptance is pending. |
| Real numerical work | The deterministic Qwen3-0.6B validation configuration matches every reference token in its declared suite, including concurrent requests and cancellation prefixes. LoRA must perform real backward passes and optimizer updates with a reproducible reference comparison. | [Q9], [Q20], [Q25]. Existing CPU evidence covers five prompts with 64 generated tokens each; broader production coverage remains required. |
| Interactive inference | Initial proposed GPU service profile: warm Qwen3-0.6B on RTX 5090, up to 128 prompt and 128 generated tokens; P99 TTFT at most 1 s and P99 inter-token latency at most 50 ms at a declared offered load. Include gateway/transport time; report the maximum sustainable load and rejection rate. | Proposed profile, not a current result or universal SLO. Larger/long-context models need separate profiles. |
| C1 resource benefit | At the same admitted inference workload and tail SLO, at least 10% more completed background LoRA training tokens/s than the strongest tuned-Linux control using the same model kernels and semantics. Report uncertainty, CPU, memory and energy costs. | Proposed research target; unsupported until measured. A gain only over eager Python does not meet it. |
| C2 recovery | For retained, validated state, first valid resumed token within 1 s of a controlled runtime reinitialization and within 5 s of initiating a planned kexec handoff. Record image loading, quiescence and reconnect costs separately and in the total. | Proposed targets. Neither arbitrary kernel-crash recovery nor GPU-context continuity is established. Cold boot and power loss are separate cases. |
| C3 isolation | Zero observed cross-tenant state disclosure or corruption in the declared fault/adversarial suite; stale descriptors/transfers cannot access a reassigned arena. Initial overhead target: no more than 5% loss in SLO-constrained goodput versus checks-disabled execution on trusted inputs. | Proposed evidence target, not a proof from finite testing. Protection requires the invariants in Section 10. |
| Reliability and accounting | After quiescence, all completed/cancelled domains have zero owned live arenas and zero outstanding references. Proposed qualification: a 24-hour mixed inference/LoRA soak and at least 10000 admission/cancel/reuse cycles, with bounded resource use and recovery records. | [Q9] motivates production capability; durations/counts are proposed qualification choices. Existing short functional tests do not meet this goal. |

The warm profile fixes an initial comparison, not the final supported workload
envelope. Every advertised model, precision, context bound and concurrency
level needs its own checked resource contract. Admission failures and overload
are reported rather than hidden by selecting only successful requests.

### 2.2 Explicit non-goals

- A general OS-construction framework, POSIX application host, Linux container
  environment or drop-in CUDA userspace replacement is outside the target
  artifact ([Q9], [Q11], [Q14], [Q24], [Q26]).
- Removing hardware page tables, all kernel tasks, or every Linux instruction
  on serving cores is not the defining property ([Q21], [Q24]). Retained
  mechanisms still need an inventory and can be replaced; this is not a
  permanent exemption from further source trimming ([Q25], [Q26]).
- Accepting arbitrary tenant-supplied native CPU code or unchecked CUDA cubins
  is outside the first isolation contract. Tenants supply data and approved
  model/adapter inputs through checked interfaces; Section 10 states the
  trust boundary. This is a proposed initial threat model, not a claim that
  arbitrary native extensions are safe.
- A CPU prototype, reference CUDA guest, replay smoke kernel or image-size
  reduction is not a substitute for production GPU inference and training
  ([Q9], [Q14], [Q25], [Q26]).
- The first LoRA design is not distributed pretraining. Broader training,
  multi-device execution and the existing four-Spark failover goal remain
  later milestones, not silently removed requirements ([Q9]).

## 3. Requirements and scientific argument

### 3.1 Requirements

| Requirement | Design consequence | Acceptance evidence |
| --- | --- | --- |
| Model specialization and real workloads ([Q9], [Q20], [Q25]) | Admit actual tokenized requests against pinned weights; preserve model semantics and support variable inputs, streaming, cancellation and concurrency. | Reference numerics, end-to-end serving and workload-specific resource limits. |
| Inference and training ([Q9]; both domains are requested by this design brief) | Requests own inference state; Jobs own mutable training state. They share a device/resource manager without sharing private tensors. | Real inference plus the LoRA workflow in Section 11, including concurrent operation. |
| Ring 0 without process/VM service abstractions ([Q11], [Q15], [Q24], [Q26]) | No user processes, per-request address spaces, user VMA/fault/swap service, libc or libcuda in the ModelOS image. | Selected-source/ELF audit plus boot and real-service context checks. |
| Continue source reduction; driver changes permitted ([Q25], [Q26]) | Delete user-facing paths at source/build boundaries; replace driver dependencies with model-owned interfaces where feasible. | Public-fork revision, resolved config, retained-caller inventory and regression evidence. |
| Robust, production-capable execution ([Q9], [Q12]) | Bounded admission, cancellation/drain, backpressure, health reporting, explicit recovery and rollback semantics. | Overload, disconnect, allocation pressure, device fault, recovery and soak tests. |
| Request-level isolation ([Q10], [Q11]) | Tenant-bound capabilities, immutable shared state, private mutable arenas, spatial and temporal checks. | Invariant review, adversarial inputs, fault injection and isolation-overhead measurement. |
| Mature load-time backend; no GPUOS dependency ([Q14], [Q21], [Q26]) | Separate compilation/recording from execution; pin supported architecture, code, resource manifest and driver/firmware compatibility. | Accepted target-model backend and kernel-only execution, not a compiler README alone. |
| Required experiments and source publication ([Q27]–[Q30], [Q32]–[Q35]) | First GPU work uses the existing g485 KVM/VFIO environment; investigate L1, L2 and K; source changes live in public forks. | Platform record, lane reports, trace/manifest artifacts and public source pins. |

These requirements are the destination. Their presence in a design document
does not certify the current prototype, hardening settings or operational
availability. Device failures may require node recovery; production isolation
does not imply that a firmware or privileged-core defect is contained locally.

### 3.2 Thesis and story

Written with the operator's consent (quotes 83, 84, 101, 188 to 195). Changing it needs that consent again (quotes 190, 191).

**Thesis.** Processes, pages, files, sockets and the driver stack beneath them were built to run arbitrary programs side by side. Large models run better when these abstractions are torn down and replaced by units that match how a model runs.

**Why they can be removed.** The boundary between user mode and kernel mode exists to contain arbitrary code. A model run is defined by a compute graph over a fixed set of compiled operators, and its weights and requests are data. The Image that carries the graph and its kernels is trusted once, when it is installed. Weights can be wrong or hostile and still only change the numbers those fixed operators compute, so a bad model costs output quality and stays out of the kernel's state. So the model runs in kernel mode, and the boundary loses its reason to exist.

**What removing the boundary gives.** The kernel now perceives what the model is doing: the graph, every Step, every tensor, KV block and expert, and data-dependent facts as they arise, such as the experts a router has just chosen for the next layer. Today this knowledge lives in user-space engines. Each engine rebuilds allocators, schedulers, memory tiers and polling threads inside a process, while the kernel beneath it manages pages, threads and file descriptors. Two resource managers do one job across narrow interfaces, and one of those interfaces is a closed driver.

**How far perception reaches.** The kernel sees what the graph and its running state reveal. Request arrivals, output lengths and the experts of later tokens stay uncertain, and policies still predict them. The gain is better information, available at the point of decision, for those policies.

**What replaces the old abstractions.** A model is an Image and its running form an Instance. Work is a Request or a Job moving through Steps of Ops. Memory is model objects: tensors, KV blocks, experts, gradients and programs, placed across VRAM, RAM and disk. One owner core posts and polls the GPU, CPU workers, disk and NIC under one mechanism, with TCP and HTTP in its loop. These units change with load (quote 101): batches, Step programs, placement, core roles and resident models all follow the work.

**Why this needs a new OS (quote 84).** For each capability the paper takes the strongest system built on top of Linux and the vendor stack, and records what it still pays and what stops it: a closed driver, the process lifetime, the page cache, or a graph captured for one fixed shape. Systems where building on top was easy are reported as such.

**Semantics and control (quotes 262, 264, 265, 267).** A traditional OS has control and lacks the workload's semantics, so its policies are blind. User-space engines have the semantics and lack control: physical memory, copy engines and GPU page tables are out of their reach, and every kernel submission goes through the driver. ModelOS has both, so its policies can be richer and more exact. Against LLM servers on Linux (vLLM, SGLang, Strata), which know the model too, the difference is threefold:
- more actions: physical placement, GPU page tables, copy-engine scheduling, runlist priority and preemption, GPU faults and access counters;
- cheaper decisions, so they can be finer: a Move Op and a page-table write published at a fence, rows as data with no recapture per shape, and activation as a Step;
- global scope: one VRAM budget across all models and requests.
Policies become simpler to write, as functions between Steps that produce tables, and they do more. This is policy and mechanism separation applied to model serving. The full argument, with the operator's questions, is `docs/osdi/story.md` §3.

**Position against earlier work.** Exokernels, unikernels and UKL move the application closer to the hardware and keep it a general program. Kernel-bypass dataplanes free one device for one path. Here the graph-defined workload is the reason the boundary can go, and one owner holds every device, every model and the whole lifetime of each model.

**Scope, stated plainly.** Engines on Linux can use the same model knowledge, so the evaluation measures what removal adds beyond the strongest of them. Operators and the structure of the Image are trusted at install. Weights and requests are untrusted data, and every index derived from model output is bounds-checked before use. Isolation between models covers per-model memory budgets (quote 186); stronger tenant isolation is future work. Routing-driven placement applies to routed models, and every other model benefits through the rest of the design.

**Many-model host experiment (quotes 225, 233).** The story above stays frozen; this is one experiment under results 1, 2 and 5, not a headline. One GPU host serves many models with bursty traffic from real traces. It reports how many models one GPU hosts at the same SLO against vLLM sleep mode, CRIU restore, ServerlessLLM-style loading and a one-process multi-model engine. The corrected simulation (`experiments/headline-sim`, `9d29e980`) predicts a tie with the strongest of them at a 500 ms first-token SLO, and 1.47x on Qwen3-0.6B at 100 ms. The lead over vLLM sleep mode and per-process Linux serving comes from the per-process cost they carry. The real run reports what it measures.

**Why an OS, measured (quote 225).** Each result gets the control that a reviewer would name:
- short requests against a C++ server (TensorRT-LLM);
- cold start against pre-materialization plus a snapshot;
- result 1 against Linux given 36 and 40 GiB, to find how much memory Linux needs to match ModelOS at 32 GiB.

**Single-model floor (quote 225).** Every Qwen model under test (Qwen3-0.6B, Qwen3-8B, Qwen3.8-Flash-Next) runs near or above the strongest of Strata, vLLM and SGLang on its own scenes, so no gain of the many-model host comes from a weaker single model.

**What the evaluation must show, one result per abstraction removed.**

| Removed | Replaced by | Result to show |
|---|---|---|
| Pages, LRU, faults | Object groups, placement driven by what the graph reveals | Models together well beyond VRAM still served near full hit rate, against LRU and static profiles, and with Flash ahead of the same models co-located on Linux, whose two processes cannot keep the Expert bank resident in the same memory; Qwen's time per token there stays behind until device semaphores replace Flash's spin waits (quote 206) |
| Processes | Image and Instance | Model switching and cold start well ahead of sleep, checkpoint and fresh-process baselines |
| Scheduler, captured graph shapes | Steps with rows as data | Concurrent throughput equal to the strongest engine at every SLO rate it sustains, closer to the bar where both miss it, ahead above saturation, with about half its first-token latency and less host CPU (quotes 203, 206) |
| Sockets, kernel network path | TCP and HTTP in the owner loop | Short-request latency, with the source of the gain broken down |
| Files, page cache, driver allocation | Model objects placed directly | Activation and loading time, memory available to the model |

The [motivation evidence](research/motivation-numbers.md) and [related work](related-work.md) supply exact conditions and precedents. Early numbers leave this story in place until the design has been built and measured (quote 86).

## 4. System model and interfaces

The following is a proposed internal contract, not a declaration that these
APIs already exist. Model-specific Rust interfaces are the target ([Q14]);
the C prototype supplies executable semantics to preserve. The object names
retain the current design's vocabulary ([Q9], [Q10], [Q24]).

### 4.1 Objects, ownership and operations

| Object | Owns / identifies | Conceptual operations and result |
| --- | --- | --- |
| Model Image | Immutable weight/code hashes, architecture/precision, tensor layouts, allowed kernels, resource bounds, firmware/driver/trace compatibility, checkpoint schema. It is a versioned model artifact, not a process executable. | `validate(image, platform) -> ImageHandle`; reject incompatible code/layout/trace before acquiring live device resources. |
| Model Instance | One loaded image generation; immutable base weights/code; backend resources and shared prefix-cache objects; reference counts for Requests/Jobs. | `load`, `activate`, `quiesce`, `retain`, `restore`, `retire`; readiness requires validated mappings and completion path. |
| Request | Tenant/session identity, request generation, model/adapter version, prompt and output budget, deadline class, private KV/scratch, output sequence and cancellation state. | `admit -> RequestHandle or rejection`; `advance`, `cancel`, `poll/stream`, `release`. No operation accepts a tenant-supplied raw address. |
| Job | Tenant-owned training configuration, dataset cursor, RNG, private adapter/gradient/optimizer state and checkpoint generation; references immutable base weights. | `admit_job`, `run_microbatch`, `commit_step`, `checkpoint`, `pause/cancel`, `publish_adapter`, `release`. |
| Task | One bounded unit of CPU, GPU or I/O work; references its owner and exact buffer generations; completion fence and device epoch. | `submit(owner, typed inputs, output capability)`, `complete`, `abort/drain`; no arena is freed merely because a CPU submission function returned. |

Handles contain object identity and generation; tenant authorization is checked
against the gateway-bound session and node ownership table. A handle is not a
kernel pointer. An invalid or retired handle fails without allocating work.
No operation lets the network frontend choose kernel/GPU addresses or RM IDs.

The device manager is the exclusive software owner of a GPU's channels,
queues, mappings, firmware lifecycle and reset epoch. Requests and Jobs receive
checked resource capabilities, not ownership of the device itself. The same
rule applies to NIC queues and persistent-storage buffers. Device sharing
policy may evolve without exposing processes as the tenant boundary.

### 4.2 State machines

```text
Model Image:    candidate -> validated -> available -> retired
                           \-> rejected

Model Instance:
  unloaded -> loading -> ready -> quiescing -> drained -> retained
                 |         |                      |          |
                 v         v                      v          v
               failed    failed                 retired   restoring -> ready
                                                            \-> failed

Request:
  received -> validated -> admitted -> prefill -> decode -> completing -> done
      \----------> rejected                 |         |
                                          +---------+-> cancelling -> draining
                                                                      -> cancelled
  Any admitted state may fail; failure still drains or quarantines resources.

Job:
  admitted -> runnable -> forward -> backward -> accumulate -> optimizer commit
                  ^                                |               |
                  |                 next microbatch+---------------+
                  +---------------- next step ---------------------+
  At a supported boundary: checkpoint -> paused -> runnable, or drain -> done.

Task: prepared -> queued -> executing -> completed -> references released
                       \-> cancelled-before-submit -> references released
  Executing work: cancel requested -> draining -> completed or quarantined.
```

`received` is gateway/control-plane work; it need not allocate a node Request.
Admission reserves the complete declared resource envelope or rejects the
operation. `ready` cannot be inferred from a loaded image or successful PCI
probe. Loading failure releases only resources whose completion/lifetime is
known; uncertain device users cause quarantine.

A Request has one scheduler owner at a time. Its model/adapter version remains
fixed across all emitted tokens. A shared prefix is immutable, reference-counted
and keyed by model, tokenizer/layout, tenant-sharing policy and adapter version;
a cache hit does not bypass ownership validation. Request completion and
descriptor reclamation are distinct when transport buffers remain in flight.

### 4.3 Admission, scheduling and cancellation

The first proposed scheduler uses deadline-aware inference queues with fair
tenant accounting and background training quanta. It reserves worst-case KV,
scratch and descriptor capacity from the image's supported shape bounds.
Accounting covers physical memory, device memory where separate, work queued
on each device, and output buffers. Tokens consume the admitted budget rather
than triggering unbounded allocation. Unknown worst-case cost is a reason to
withhold an SLO guarantee, not to claim an exact resource prediction.

Inference advances by bounded token/layer work. Training yields at declared
microbatch/layer/optimizer boundaries. Persistent GPU execution must implement
cooperative quiescence and publish completion fences; a persistent kernel is
not automatically preemptible. The maximum non-yielding work must fit the
advertised deadline envelope. A training task cannot consume slack already
reserved for an admitted inference deadline.

Cancellation first stops new submissions and marks the Request generation as
cancelling. Queued work is removed; executing work drains or is quarantined.
Output already transmitted can race with cancellation, so the protocol carries
token sequence numbers and a terminal state. After terminal acknowledgement,
the gateway rejects late output from that generation. Physical reuse waits for
CPU, GPU and NIC references to retire, not just cancellation acknowledgement.

The current [minimal service](minimal-serve/README.md#request-domains-and-transport-s3s4)
has eight admitted domains, per-domain arenas, four workers and round-robin
token steps. That is working CPU behavior, not the proposed deadline scheduler
or a secure multi-tenant protocol.

## 5. Trimmed Linux substrate

### 5.1 Execution boundary and source ownership

ModelOS enters a built-in service supervisor after kernel initialization. The
final service kernel does not exec init or provide a userspace syscall ABI;
user execution support is removed from the selected source/build, rather than
guarded by panic stubs ([Q11], [Q15], [Q24]–[Q26]). A kernel task with an
internal PID is not a user process. The destination remains a Rust model
runtime; a C supervisor/engine is an intermediate implementation ([Q14], [Q25]).

Linux and NVIDIA modifications belong to the public forks requested in [Q30].
The implementation's [source pins](../kernel/sources.env) and
[publication record](kernel-trim/README.md#public-fork-publication-quote-30)
are the rebuild authority. The design does not create a second patch stack or
require an unchanged NVIDIA driver ([Q26]).

| Retained mechanism / proposed boundary | Why it remains | Removed service abstraction |
| --- | --- | --- |
| Kernel tasks, stacks, context switching and executors | Current worker/driver/workqueue callers; later replacements must preserve their lifecycle contracts. | User process creation/exec, per-request PID/address space and POSIX process policy. |
| IRQ/NMI, timers, locking and RCU | Device completion, asynchronous progress, timeouts and safe reclamation. | Signals and syscall/user-return paths for application execution. |
| Physical pages, slab/per-CPU allocation and explicit kernel mappings | Runtime/driver storage, kernel stacks, BARs, DMA and code mappings. | User VMAs, demand paging, COW, swap and process memory accounting. |
| Kernel page tables and text-patching root | CPU execution and kernel text patching; `vmap`/`ioremap` remain where actual drivers require mappings. | Process address spaces and a virtual-memory service exposed to Requests/Jobs. |
| PCI, DMA/IOMMU and modified NVIDIA RM or L2 replacement | Enumerate devices, constrain/translate DMA, manage GPU queues/MMU and completion. | Character devices, ioctl/mmap/user pinning and the CUDA userspace interface. |
| Built-in firmware lookup and explicit image storage | Matching signed GPU firmware and immutable model/code inputs without a root filesystem. | Firmware user helpers, executable/rootfs dependency and implicit page-cache loading. |
| Kernel network/device support in a serving profile | Token transport and flow control, initially kernel TCP and a supported NIC/virtio path. | User socket ABI; network support is not required in a boot-only profile. |
| Console and bounded diagnostics | Boot/fault evidence and recovery visibility. | A general userspace administration environment on the model node. |

The current trim profile deletes VFS and user MM; the independently built CPU
serving prototype still retains internal VFS/socket/MM infrastructure. They
must not be presented as one already-integrated image. The GPU profile has
compiled-in RM with its user frontends removed, and GPU work has since run on it:
ring-0 images restore and serve captured production kernels ([status](STATUS.md)).
RM and firmware remain substantial dependencies, and arbitrary-fault recovery and
complete lifecycle management are not qualified. The earlier boundaries are recorded in the
[trim report](kernel-trim/README.md#trim-checkpoint-before-the-runnable-gpu-test)
and [CPU service report](minimal-serve/README.md#kernel-specialization-and-evidence-s5).

The existing implementation has a service mapping plus a separate kernel-only
text-patching root, and driver `vmap`/`ioremap` can populate mappings. The old
design's absolute “one static mapping that never changes” statement is
therefore inaccurate. The proposed service contract is stable mappings for
admitted object lifetimes, with explicit privileged mapping changes at
load/unload/recovery boundaries. This retains the operator's absence of a
traditional process/VM abstraction ([Q24], [Q26]); it does not claim that all
page-table mechanisms have disappeared.

## 6. Architecture, gateway and network

```text
Build / record environment (ordinary Linux; outside ModelOS execution)
  pinned model + mature backend -> cubins + layouts + resource/check manifests
  full NVIDIA stack -> normalized symbolic L1/L2 bring-up and compatibility data
                                     |
                              validated Model Image
                                     v
ModelOS kernel-only node
  Rust core: Instances / Requests / Jobs, admission, scheduling, ownership
  CPU tasks: protocol, required local control, completion and accounting
  GPU path: L1 RM replay | L2 GSP/MMIO replay | K preparation/handoff
  persistent executor + compiled prefill/decode/training work
  retained or replaced Linux device/hardware mechanisms
                                     ^
                         private checked token/job protocol
                                     |
External gateway (ordinary Linux)
  TLS/auth, tokenizer/text API, quotas, routing, stream sequencing, telemetry
```

This separates external integration from the model-specialized node while
preserving the kernel-only runtime boundary ([Q9], [Q11], [Q24]–[Q26]). The
gateway is a proposed architecture component already present in the design,
not an authorization to deploy a public service. The full stack used for
recording or K preparation is not allowed to remain as a hidden node-side
userspace helper after ModelOS takes control ([Q25], [Q26], [Q32]–[Q35]).

The gateway binds tenant identity to an authenticated node session, resolves
model/adapter versions, tokenizes inputs, applies external quotas and exposes
text APIs. The node independently validates lengths, budgets, capabilities and
ownership; it never trusts a gateway-supplied address or treats external quotas
as its physical-memory admission policy. Frame size, outstanding requests and
stream buffers are bounded. Slow or disconnected readers trigger backpressure
and eventual cancellation rather than unlimited retained KV.

The final tables run HTTP, tokenization and detokenization inside ModelOS
(`serve/cpu-text`, selected by `--native-text-gateway` in
`serve/gpu-l1/production/run.py`), because the comparison is the complete
request (quote 90, plan section 3). 128/128 B64 passed its token gate on this
path under the shared launcher on 2026-11-05; the other shapes of plan section 2
are pending, and the external gateway stays the code default until they pass.
The gateway above remains the place for TLS, authentication and routing, which
are not implemented.

The initial transport is kernel TCP with compiled-in network configuration;
RDMA is a later path with explicit buffer registration and lifetime rules.
The current [wire protocol](minimal-serve/README.md#request-domains-and-transport-s3s4)
is a functional single-request-per-connection token protocol. Tenant/session
capabilities, replay-safe identities and recovery sequencing require a
versioned extension; this proposal does not claim the existing frames provide
those properties.

Management operations use image/object lifecycle requests over the checked
control plane. They do not introduce a shell, process launcher or filesystem
interface into ModelOS. Gateway and node health records distinguish accepted,
queued, executing, completed, cancelled and failed requests, including overload
and rejected admissions.

## 7. Megakernel and load-time specialization

**Status (2026-11-05).** Serving does not use a megakernel. Its kernels come
unchanged from the production engine, captured once on Linux and restored
(quotes 61 and 63; section 0). From M6 the OS launches these kernels itself, at any shape (quote 109). Each hardware dispatch costs 1.326 µs, about
0.43 ms of a 324-dispatch step (B16 on Linux, `bf5ed91`), so the `gpu` lane now fuses
existing production kernel source. The compiler candidates below are the earlier
route; the contract stays for a compiler backend if one is reopened.

The mature existing backend remains required; GPUOS remains excluded
([Q14], [Q21]). Mirage MPK is a compiler candidate, Hazy provides narrower
model-specific implementations, and other target demos are leads. The
[backend audit](research/feasibility.md#megakernel-backends-and-the-target-gpus)
does not establish a mature, feature-complete compiler port for both sm_120
and sm_121. The old design's “fallback certainly runs on both platforms” is
not an accepted target-model qualification.

The builder emits architecture-specific cubins, immutable constants, tensor
layouts, launch/resource metadata and the set of allowed memory operations.
The node checks them against the image/platform identity before allocating
resources. Recording libcuda does not by itself extract cubin relocation,
module globals, stack/local-memory or compiler resource requirements; those
must become explicit manifest data.

A persistent executor consumes checked Request/Job tasks and executes the
compiled model work. Prefill, decode, backward and optimizer work can have
different shapes and quiescence boundaries. Dynamic arrivals and batching are
runtime scheduling inputs; they do not justify a runtime JIT, tenant code
loader or libcuda dependency ([Q14], [Q26]). Reset, recovery, image replacement
or a deliberately drained reconfiguration can require a new launch. “One
launch forever” is not a reliability contract.

The design aimed to use megakernels wherever the selected backend supports the
required model semantics. Ancillary prefill/backward kernels may remain separate
(D1 in Section 15).

## 8. GPU bring-up by record/replay and kexec

**Status (2026-11-05).** L1 capture and restore is the serving path today. L2's goal,
bring-up without RM, is reopened by quotes 96 to 99 as milestone M3 of the Target OS,
as replay at fixed physical addresses and not as pruning RM. Kexec (K1, K2) stays
history: its results stay under `results/archive/experiments/gpu-kexec/`, failures
included, and later text that leans on it, such as section 9.2 and D2, describes that
earlier work.

### 8.1 Common contract

The operator requested trying recording/replay and Linux-then-kexec approaches
([Q32]–[Q35]). L1/L2 are the current design's proposed recording boundaries.
The end product submits through the modified kernel driver or replacement
without libcuda or CUDA userspace ([Q26]). A recorded userspace ioctl is an
observation of an RM operation, not a requirement to restore a character
device/ioctl layer inside ModelOS.

Normalize handles, device/channel IDs, GPU/CPU addresses, allocation results,
firmware-dependent values and output references into typed symbols. Rebind
them to resources acquired during replay. Trace operations carry dependencies,
expected replies, bounded waits, failure cleanup and permitted memory ranges.
Captured memory/register contents are not blindly trusted executable state.
Trace compatibility includes GPU identity/architecture, firmware/VBIOS,
driver/RM revision, reset state, object classes and image/code hashes.

GPU admission opens only after initialization, mappings, a checked write and
completion, synchronization and cleanup succeed. Ring wrap, cancellation and
fault/drain behavior need separate evidence before connecting a real model.
A response from GSP or successful PCI enumeration is not launch acceptance.

### 8.2 Paths and acceptance boundaries

| Path | Preparation and ModelOS action | Required retained state / acceptance | Current evidence |
| --- | --- | --- | --- |
| L1: RM API | Record context/resource creation, mappings, cubin setup and submission memory on the full stack. Replay symbolically through the built-in direct-RM bridge; retain RM, omit libcuda and user frontends. | Fresh-boot resource creation; validated QMD/GPFIFO/USERD and memory visibility; checked execution and drain/free; then persistent request work. | Demonstrated 2026-11-01: a fresh kernel-only guest (no user space, no libcuda) replayed the recorded bring-up through the built-in RM, ran one persistent kernel for 441 steps and decoded Qwen3-0.6B with 320/320 tokens matching the CPU/FP32 reference ([L1 report](gpu-serve/l1.md)). Single CTA, one recorded trace; general replay and concurrency pending. |
| L2: GSP RPC/MMIO | Record RM-to-GSP messages, replies, register accesses and the memory/DMA structures they reference. Replay the necessary state machine with matching firmware and a smaller control layer. | Dynamic replies, timers/IRQs, DMA addresses and reset/firmware state reconstructed safely. Any retained RM portion must be accounted for. | [Recorder and classification report](gpu-serve/l2.md): the three reported capture gaps are closed; a kernel-only guest runs the checked cubin with built-in RM, and GSP queue RAM with its 129 live PTEs is Linux-DMA-owned. Named RM text is 17.94% below native0 (82.06% remains); independent RM-free bootstrap is not qualified. |
| K1: Linux preparation, normal kexec shutdown | Prepare compatible image/state under Linux; quiesce devices, preserve selected RAM, enter ModelOS, reinitialize through its own device path. | Validate retained data; reconstruct driver objects, mappings and GPU contents as needed. Record actual shutdown/reset branches and include their cost in recovery time. | [K report](gpu-serve/kexec.md): stock-to-stock KHO RAM continuity passes; the ModelOS receiver links, and GPU K1 passed 2026-11-01 (warm reinitialization, checked first token). |
| K2: Linux preparation, live device-context adoption | Preserve compatible device/firmware context while changing kernels, with explicit old/new ownership transfer. | Retain all DMA-visible memory and translation dependencies; stop old owners; prove new RM/replayer adoption, stale-work exclusion and rollback behavior. | Measured negative: the new RM stops at its WPR2 guard with `NV_ERR_INVALID_STATE` (`0x40`) because WPR2 is already up. This is a source-bound rejection, not a claim that adoption is impossible. |

For L1/L2, fresh guest boot and compatible reset state are the initial replay
boundary. K is a separate experiment and must not inherit that fresh-reset
assumption. For both K variants, the post-handoff image remains kernel-only
([Q25], [Q26], [Q35]). K1 retaining bytes is useful, but does not establish
K2 retaining a live GPU context or zero-copy VRAM continuity.

### 8.3 Development platform and prior art

First GPU tests belong on g485 through the existing KVM/VFIO Workspace, with
both GPU and Thunderbolt assigned, as directed in [Q27]–[Q29]. The
[server-manage platform record](https://github.com/agent-sight/server-manage/blob/main/docs/configuration-decisions/2026-10-31-vfio-dev-template-g485.md)
documents template deployment and PCI enumeration. The subsequent
[ordinary Linux reference](gpu-serve/README.md#step-1-ordinary-linux-reference--passed)
adds checked sm_120 computation. This supersedes the old design's statement
that GPU bring-up is planned only on dedicated bare metal. It does not prove
the final ModelOS GPU path or universal reset reliability.

The single-GPU experiment lock and host recovery policy belong to the platform
and GPU lanes; they are not the runtime tenant scheduler. This design lane
does not change host bindings, reset a device or start a guest. Known FLR and
Thunderbolt reset limitations remain in the platform record and
[feasibility report](research/feasibility.md#rtx-5090-vfio-reset-defect).

[GPUReplay, ASPLOS 2022](https://par.nsf.gov/servlets/purl/10325027), Sections
1–3, is a close record/replay precedent for integrated client GPUs. ModelOS's
proposed distinction is symbolic NVIDIA/GSP bring-up plus dynamic persistent
serving and object lifecycle across kernel boundaries. That distinction needs
evidence; replay alone is not a new contribution or proof of C2.

## 9. Memory model and C2 persistence

### 9.1 Platform-specific placement

| Property | RTX 5090, discrete GPU | GB10, unified physical memory |
| --- | --- | --- |
| Physical accounting | Host DRAM and GPU VRAM are separate capacity budgets. Code/weights/KV/scratch and any staging copies are charged explicitly. | CPU and GPU consume shared physical capacity; count each physical allocation once, plus metadata/reservations. CUDA free memory and OS available memory are not additive pools. |
| Default proposed placement | Immutable code/weights and active KV in VRAM; CPU queue/control and bounded pinned staging in host RAM. Exact copies follow the chosen submission path. | Explicit node-owned allocations with declared CPU/GPU access, coherence and DMA attributes; no assumption that all allocation APIs are interchangeable. |
| Access contract | PCIe movement, pinned host mappings, ordering and device completion are explicit. A shared address value is not shared storage. | Shared DRAM does not imply coherent CPU/peripheral access to a CUDA-style device allocation. The modified RM/system-memory path needs its own platform validation. |
| Mapping lifetime | CPU kernel mapping, GPU VA and IOMMU ownership are tied to the allocation generation/device epoch. | Kernel/GPU/SMMU mappings and cache maintenance obey the actual platform contract; process-MM/SVA dependencies must be removed or replaced, not hidden behind a user process. |
| kexec/recovery | Preserved host RAM is not automatically preserved VRAM or a valid GPU context. Reload/rebind costs are measured. | Preserved physical model bytes still need validated mappings, ownership and device-context reconstruction/adoption. |

These are proposed placement contracts supporting the operator's unified-memory
interest and absence of a process VM service ([Q1], [Q3], [Q21], [Q24], [Q26]).
The [memory evidence](research/motivation-numbers.md#unified-memory-allocation-and-access-path-matter)
explains why GB200 HBM results cannot be copied to GB10. It also records that
Spark GPU passthrough is unsupported by NVIDIA. That does not cancel the
explicit g485-first direction; a later Spark execution method needs separate
acceptance ([Q27]–[Q29]).

At admission, a Request receives a stable, bounded KV/scratch arena or an
equivalently checked layout from the selected compiler. Mapping tables are
internal device mechanisms, not a process paging service. First implementation
uses direct arena bounds; any more elaborate KV layout must preserve the same
ownership and no-fault/no-swap contract. Model loading owns its buffers and
can release temporary copies explicitly. No universal permanent duplicated
weight size or extra-KV percentage is claimed.

### 9.2 Persistence contract

C2 separates three properties: retained **data**, reconstructed **execution
resources**, and continuously valid **device context**. The full target keeps
Model Instance lifetime independent of runtime/kernel lifetime; partial
implementation is labeled by the property actually demonstrated.

The proposed retained-state manifest contains image/compiler/layout hashes,
physical regions and lengths, schema version, model/adapter generations,
request token/KV extents, training checkpoint identifiers, RNG/cursors,
completion sequence, ownership counts, device epoch and integrity metadata.
It stores reconstructible identifiers/offsets, not live kernel locks, task
pointers, CPU virtual addresses or function pointers from the old image.

A planned handoff proceeds as follows:

1. Stop admissions and communicate the recovery boundary to the gateway.
2. Quiesce Requests/Jobs at declared boundaries and drain tenant GPU/NIC/DMA
   work. The first K2 design retains an idle compatible device context and its
   pinned firmware/control buffers, not tenant transfers in flight across the
   handoff. A persistent executor must acknowledge a safe idle boundary.
   Unknown outstanding work prevents a clean-handoff claim.
3. Commit a versioned manifest only after its data and completion state are
   consistent. Reserve every referenced region in both kernels' memory maps.
4. Enter the new kernel; validate manifest/schema, images, integrity and platform
   compatibility before rebuilding ownership tables or exposing memory.
5. Reconstruct mappings/resources for K1, or validate/adopt the exact device
   epoch for K2. Invalidate stale descriptors and reconnect the gateway.
6. Resume only validated instances; otherwise fail closed and use an explicit
   reload/restart path with its own recovery timing.

KHO/LUO provide mechanisms for selected memory/resource handoff, not automatic
NVIDIA device adoption; the general source evidence is in
[feasibility](research/feasibility.md#kexec-handover-and-live-update-orchestrator).
The version-specific [K report](gpu-serve/kexec.md#versions-and-mechanism)
confirms KHO in Linux 6.18.57, with a different API from newer documentation.
Its stock-to-stock named-region RAM test passes. The first ModelOS receiver did
not link when KHO pulled in removed debugfs/VFS and migration/rmap/LRU
dependencies; a receiver-only integration that keeps the kernel-only contract now
links and passes GPU K1, without restoring user VM services ([Q24], [Q26], [Q35]).
That is warm reinitialization with retained data, not live GPU-context adoption.

Controlled runtime reinitialization is not recovery from arbitrary corruption
of the privileged kernel. After a panic or uncertain device writes, retained
mutable state is accepted only with a validated consistency boundary;
otherwise the node reloads/checkpoints or reports failure. Power loss destroys
ordinary DRAM retention. Durable training checkpoints and, later, replicated
state support node failover; local KHO does not replace them.

The gateway retains request identity and token sequence/acknowledgement state.
Reconnection can retry work, but cannot claim exactly-once token delivery
without a compatible durable/replicated acknowledgement protocol. The initial
proposal uses sequence-based duplicate suppression and explicit failed/resumed
states; it never silently presents a different model generation as a resumed
Request. These are proposed reliability semantics motivated by [Q9], [Q12].

## 10. C3 isolation: spatial and temporal ownership

### 10.1 Threat and trust boundary

The proposed first production threat model treats tenant prompts, token
budgets, training data, request timing and cancellation as untrusted. Only
validated Model Images and compiler-approved code enter the privileged node.
The compiler/verifier, Rust ownership core, explicit `unsafe`/FFI code,
modified driver, firmware and hardware form the trusted computing base.
Malicious native code is not admitted merely because it is packaged as a model.
This makes the request-level boundary in [Q10] concrete without claiming that
one address space isolates arbitrary kernel or firmware defects.

The load-time checker must establish the allowed tensor regions, offsets,
shape-dependent bounds, executable targets and submission resources for each
compiled operation. Runtime checks bind those operations to the actual tenant,
Request/Job generation, image generation, budget and device epoch. Trusted
library kernels need an equivalent validated access contract; “Rust core” does
not establish GPU memory safety. An unsupported operation rejects the image or
request rather than silently entering an unchecked path.

### 10.2 Required invariants

| Invariant | Consequence |
| --- | --- |
| Immutable sharing is explicit | Base weights/code and authorized prefix entries can be shared read-only; private KV, activations, adapters under update and gradients cannot be reused as another tenant's live state. |
| Every work item carries ownership and generation | Dispatch validates tenant, instance/request/job generation, arena extents and device epoch; stale handles cannot name new objects occupying the same slot. |
| Initialized extent bounds are separate from capacity | Decode cannot read KV that prefill failed to produce, even when the allocated address is in bounds. Failed admission/prefill cannot advance to decode. |
| Reference lifetime includes asynchronous users | CPU tasks, queued/executing GPU work, DMA/RDMA and NIC transmission references all retire before reclamation. A CPU cancellation flag is not proof that a transfer stopped. |
| Reuse requires quiescence | Generation checks reject stale logical work; outstanding DMA must also be drained, cancelled with acknowledgement or confined to quarantined storage. A generation increment alone cannot stop a stale physical write. |
| Unknown completion fails closed | Device timeout, abort or transport failure stops new submissions to affected resources; mappings stay pinned/quarantined until safe release or reset/recovery. |
| Recovery changes the epoch | The new owner cannot accept old descriptors, completions or output as current work; retained state is revalidated before publication. |

The request lifecycle in Section 4 and the C2 manifest use these same
invariants. A cancellation may become terminal for the client while resources
remain quarantined; accounting must expose both states. Quarantine consumes
capacity and triggers bounded admission/backpressure, not an unreported leak.
Once safe, buffers are initialized or sanitized before exposure to a new owner.

The [KV incident evidence](research/motivation-numbers.md#cross-request-kv-exposure-primary-incident-and-advisories)
shows why bounds alone are insufficient. Tests need adversarial admission,
failed prefill, cancel/reuse races, delayed completion/DMA, wrong generations,
cache-key separation, malformed frames and recovery with stale work. Passing a
finite suite is evidence for the stated threat model, not a formal proof or
permission to claim arbitrary multi-tenant isolation.

## 11. Training domain: first concrete LoRA design

Production capability includes real training work rather than a placeholder
background loop ([Q9]). The first proposed configuration is Qwen3-0.6B LoRA on
the same immutable base checkpoint as the CPU reference, beginning on RTX 5090
under the required g485 development path ([Q20], [Q25], [Q27]–[Q29]).

**Proposed initial configuration:** frozen BF16 base matrices; rank-8 LoRA on
the query and value projections; sequence length 256; one sequence per
microbatch; eight microbatches accumulated per optimizer step; FP32 adapter
master parameters, gradients and AdamW state. These choices make a concrete
reproducible first design, not operator requirements or a restriction on later
tuning. The image manifest determines actual memory needs and supported
forward/backward operations; it must reject shapes it cannot execute safely.

The gateway supplies tenant-authorized token/label batches and a reproducible
dataset cursor. It does not run the training computation. A Job owns input
buffers, activations or declared recomputation state, low-rank parameters,
gradients, optimizer state, RNG and step counter. Shared base weights stay
immutable. The load-time backend must supply checked forward, backward,
gradient accumulation and optimizer kernels without a user-space framework in
ModelOS ([Q14], [Q26]); inference-only backend support does not complete this.

At each microbatch boundary, the scheduler may yield the Job to inference.
Partial gradients remain Job-owned. An optimizer commit publishes a complete
step generation only after all participating updates finish. A checkpoint
contains adapter parameters, optimizer state, RNG and data cursor from the
same committed step; cancellation either finishes that commit or restores the
previous one. There is no half-updated checkpoint presented as resumable.

Publishing an adapter creates an immutable adapter generation. A serving
Request retains one adapter generation for its entire token sequence; training
never modifies that generation in place. New requests can use the new adapter
after validated publication, while old requests drain before its predecessor
is reclaimed. Prefix sharing includes the adapter generation in its identity.

Numerical acceptance compares loss, gradients, updates and resumed execution
against a pinned independent framework reference outside ModelOS. The Job
configuration records learning rate, AdamW coefficients/epsilon/decay, seeds,
batch order and precision. Proposed initial limits are
`abs(loss - reference_loss) <= 1e-4 + 1e-3 * abs(reference_loss)` and
`L2(actual - reference) <= 1e-5 + 1e-2 * L2(reference)` for each gradient/update
tensor. These include absolute floors near zero, require review for the actual
backend, and are not universal LoRA accuracy guarantees. A real step must
change the adapter and pass reload/
checkpoint-resume comparison. Training and inference then run together under
the C1 workload; isolated training throughput alone does not establish C1.

## 12. Claims and evaluation contract

The architecture is the operator's objective ([Q8]–[Q11], [Q24]); C1–C3 are
research claims to test, not operator promises of a performance outcome.
The [test plan](test-plan.md) owns test implementation and acceptance
records ([Q36]); this proposal does not edit it or report unrun suites.

| Claim | Testable statement and decisive comparison | Failure / partial result |
| --- | --- | --- |
| C1: model-native resource ownership | Higher SLO-constrained serving/background work efficiency from joint resource ownership. Compare tuned Linux plus the **same core, model code, numerical semantics, request protocol, capacity and admission envelope**; then compare current optimized vLLM/SGLang/TRT-LLM as service references. Measure P99 TTFT/ITL, goodput, training progress, CPU, memory and energy. | A megakernel-only improvement, lower application CPU with higher total CPU, or an unmatched batch/capacity result does not establish the OS claim. A matching/winning Linux control is a negative result for that condition. |
| C2: persistent model-object lifetime | Validated instance/request/job data survive controlled reinitialization and planned kernel handoff; measure total pause and resumed correctness. Separate K1 data retention/reconstruction from K2 live-context adoption. Compare like timing boundaries with reload and compatible checkpoint/restore alternatives. | Retained bytes alone are partial; lost GPU context is reported. No fixed extra-KV percentage or “minutes to seconds” improvement is inferred from unrelated models/engines. |
| C3: request isolation in one privileged address space | Load-time checking plus runtime ownership prevents cross-request/tenant spatial and temporal state access within the stated TCB. Compare faults/races with checks on/off; measure SLO-constrained overhead using identical kernels and workloads. | No observed leak in ordinary generation, Rust compilation, or a bounds-only check is insufficient. Unchecked operations and unresolved DMA lifetime paths block the isolation claim. |

The initial workload matrix retains the existing design: Qwen3-0.6B,
Llama-3.2-1B and Qwen3-8B on RTX 5090; Qwen3-30B-A3B on GB10; variable-length
real request traces such as BurstGPT; and background LoRA. Model/precision/
context/platform combinations become qualified separately. The first working
CPU configuration is a control and integration artifact, not evidence of all
these workloads ([Q9], [Q20], [Q21], [Q25]).

Use literature for known motivation numbers ([Q22]); measure current artifact
behavior, missing attribution and acceptance. A run records source/config/
firmware/image hashes, kernel/backend versions, tokenization, prompt/output
lengths, concurrency, arrival trace/rate, tuning, warm/cold state, load boundaries
and rejected requests. Repeated independent runs and appropriate uncertainty
are required for performance claims; single shared-host boot/service samples
remain functional observations.

ServerlessLLM/BlitzScale are loading/scaling precedents; Caladan-style policies
and LithOS are scheduling precedents where compatible artifacts permit fair
comparison. They do not all become mandatory reimplementations. The
[competitor matrix](research/competitors.md) records actual author baselines
and reproducibility limits. The same-backend Linux comparison is essential to
separate OS contribution from a changed execution engine.

## 13. Milestones and evidence-backed status

This table refines, rather than discards, the current M0–M4 roadmap. M1's
working C CPU service, Rust boot entry and future Rust/GPU runtime are separate
deliverables. **In progress** identifies an incomplete selected track; it does
not assert that a process is currently running. **Blocked** identifies a
specific unmet dependency, not abandonment of the goal. The table stops at the
state before plan version 2: [`STATUS.md`](STATUS.md) is the current code inventory
and [`results/README.md`](../results/README.md) the current index of numbers.

| Milestone | Status at snapshot | Evidence and remaining boundary |
| --- | --- | --- |
| M0: literature and baseline map | **Done** for the published survey; gaps remain explicit. | [Research index](research/README.md), [competitors](research/competitors.md), [numbers](research/motivation-numbers.md). No target-specific OS residual fabricated. |
| M0: source-trimmed kernel and Rust entry | **Done** for the tested no-GPU profiles. | [Trim current result](kernel-trim/README.md#trim-checkpoint-before-the-runnable-gpu-test), [publication boot](kernel-trim/forks/publication-boot.log). Four CPL-0/mm-none workers and actual source/ELF audits; not GPU operation. |
| M0: public source/build pins | **Done** for published Linux/driver snapshots. | [Publication](kernel-trim/README.md#public-fork-publication-quote-30), [sources.env](../kernel/sources.env). Publication and no-GPU rebuild are distinct from hardware execution ([Q30]). |
| M1: minimal real CPU serving | **Done** for its documented configuration. | [CPU service acceptance](minimal-serve/README.md#kernel-specialization-and-evidence-s5), [results](minimal-serve/results.json). Five-by-64 token equality, concurrency/cancel and quiescent arena counters; no GPU or production claim. |
| GPU development platform | **Done** for deployed template, passthrough enumeration and reference computation. | [Read-only infrastructure record](https://github.com/agent-sight/server-manage/blob/main/docs/configuration-decisions/2026-10-31-vfio-dev-template-g485.md), [reference result](gpu-serve/reference-result.json). Ordinary Linux, not ModelOS ([Q27]–[Q29]). |
| M1: Rust core plus mature target GPU backend | **In progress**: the GPU TCP service runs through Rust Image, Instance and Request objects, with admission, scheduling, cancellation and release in the core and no GPU kernel changes (2,304/2,304 tokens, 28/28 Requests released). The first OS decision tested, a mixed-SLO scheduling policy, gains about 7.5% on ModelOS (853.3 -> 917.0 tok/s) and equally on Linux (860.6 -> 926.1), so C1 is not shown. | [One-page argument and results](osdi/abstractions.md). Image lazy loading, retain/restore, Job and Task are not done. |
| M2: L1/L2 bring-up and persistent model service | **In progress**: L1 replay demonstrated on the RTX 5090 (320/320 tokens); the DPS whole-request cubin runs natively through recorded L1 bring-up (550.29 tok/s against 546.17 on Linux, same cubin, no TCP); SGLang's production kernels now run behind TCP on the Rust objects at 784.74 tok/s at 128/128 B1 and 2344 at B4 with real GPU batching (`f022653`); B16 over TCP is pending, and the earlier AlpinDale image remains a control. L2 recorder done and launch-mapping gaps closed; replay without RM still pending. | [GPU lane status](gpu-serve/README.md#l1-and-l2-recordreplay), [L2 report](gpu-serve/l2.md), [DPS optimization and OS pair](megakernel/optimization/README.md), [direct-RM component](kernel-trim/trim/direct-rm.md). Full-driver cubin recordings do not establish replay or GPU model serving ([Q26], [Q32]–[Q34]). |
| M3 prerequisite: stock-kernel KHO RAM continuity | **Done** for the RAM-only test. | [K results](gpu-serve/kexec.md#results), [RAM JSON](../results/archive/experiments/gpu-kexec/results/ram-result.json). Warm KHO boot and byte validation pass; no model/GPU is involved ([Q35]). |
| M3: ModelOS K1/K2 and C2 | **K1 passed 2026-11-01** (trim lane's KHO receiver: warm GPU reinitialization and a checked Qwen first token, `gpu-serve/kexec.md`); **K2 failed**: RM rejects adoption of a running GSP at the WPR2 bootstrap guard, recorded as a measured negative result. C2 is now data retention + reconstructed execution (D2), demonstrated in the warm case; kernel replacement now has 15 positive guests with 120 exact continuation tokens plus a corrupted-state rejection, but ModelOS pause medians of 6.030/6.138 s miss the 5 s C2 target. | [K report](gpu-serve/kexec.md#required-trim-lane-integration-before-k1k2), [build result](../results/archive/experiments/gpu-kexec/results/modelos-build-result.json). K2 remains the source-bound live-WPR2 rejection, not a claim that context adoption is impossible ([Q35]). |
| M3: C3 spatial/temporal protection | **Blocked** on checked GPU code and complete asynchronous ownership path. | [CPU domain scope](minimal-serve/README.md#what-remains-for-the-gpu-path), [incident evidence](research/motivation-numbers.md#cross-request-kv-exposure-primary-incident-and-advisories). CPU arena accounting is useful partial evidence ([Q10], [Q26]). |
| Unified test entry point and reruns | **In progress**: clean snapshot `6d07b35` passes `tests/run.sh all` (26-patch deletion series; unit, kernel and integration; serving source/pin binding), and the earlier `do_mmap`, `handle_mm_fault`, `start_thread`, `user_mode_thread` static failure is resolved for that built image. A later all-run at `8696ff2` failed integration on ENOSPC on the shared PVC, with no product verdict; its retry is unread as of 2026-11-02 19:05 UTC. | [Test plan](test-plan.md), [runner](../tests/run.sh), [2026-11-02 summary](../results/archive/docs/test-results/2026-11-02-summary.md). GPU performance status remains `not_run` in this entry point ([Q36]). |
| M4: real LoRA, mixed workloads, soak and failover | **Blocked** on GPU forward/backward, checkpoint and isolation acceptance. | Section 11 is a proposed first design; current [CPU report](minimal-serve/README.md#what-remains-for-the-gpu-path) and [research gaps](research/README.md#evidence-still-missing) contain no completed training/failover result. The four-Spark goal in the current design remains future work ([Q9]). |

As other lanes publish further L1/L2/K and test artifacts, Claude can update this table
from their recorded results. No lane's working tree or GPU is required to
adopt the design text, and this proposal creates no competing runtime or
experiment ([Q37]).

## 14. Risks and open engineering questions

- **Backend feasibility.** A compiler may support datacenter Blackwell without
  supporting RTX/GB10 instructions, model features or the kernel-only loader.
  Training/backward support is another qualification, not implied by decode.
- **Replay completeness and compatibility.** CPU-written submission memory,
  asynchronous GSP behavior, hidden allocation and firmware dependencies may
  defeat a reduced trace. L1 may retain substantial RM; L2 may require more
  live control logic than anticipated. Neither outcome authorizes silently
  retaining libcuda ([Q26]).
- **Kexec safety.** Driver shutdown, IOMMU teardown, active DMA, firmware state
  and crash consistency can invalidate retained objects. K2 may remain
  infeasible; report that result without relabeling K1 as context continuity.
- **Isolation and fault containment.** An error in trusted native code or
  firmware can corrupt the node. Load-time verification must cover actual
  generated code and layouts, not just a high-level graph. Prototype hardening
  reductions and no-reclaim allocation paths need production review.
- **Allocator forward progress.** The trim report records that no-fail callers
  can wait indefinitely without reclaim. Reserved emergency capacity, bounded
  admissions and replacing such callers are proposed remedies; a small boot
  footprint does not certify pressure/recovery behavior.
- **Causal benefit.** Tuned Linux with the same execution backend may match
  ModelOS. Queue capacity, protocol and graph/code changes can dominate tails.
  Keep negative results and total resource costs visible.
- **Production coverage.** Longer contexts, numerical edge cases, tokenizer
  compatibility, multi-tenant protocol/authentication, training durability,
  power/thermal variation and long-term operation remain beyond current
  functional checks. CPU prototype throughput is not a GPU production SLO.
- **Platform/recovery coupling.** g485 passthrough is now evidenced, but FLR
  failures can still require host recovery. Spark passthrough support does not
  follow from the desktop result. The design must not assume safe automatic
  recovery on either platform without its own evidence.

The earlier draft's venue-timing remark is not a technical acceptance criterion.
No publication deadline is inferred from it; claims are governed by evidence.

## 15. Decisions taken (2026-11-01)

The operator directed that design questions are Claude's to decide from the
evidence, record, and act on ([Q40]). Each decision lists the evidence it rests
on and the condition that would reverse it. Lanes implement these; a lane that
believes the evidence has changed argues it in its own report.

**D1. Megakernel scope.** The load-time-compiled execution set may contain
several kernels (for example separate prefill, decode and, later, backward and
optimizer kernels); one whole-model kernel is not required. What is required:
the set is compiled at load time from the mature backend, its memory and launch
metadata are checked by the node, and no runtime JIT or libcuda exists in
ModelOS ([Q14], [Q21], [Q26]). *Evidence:* no mature backend found fuses all
inference and training shapes ([backend audit](research/feasibility.md));
recording/replay already removes the launch-rate dependence that a single
mega-kernel was meant to address (L1, `gpu-serve/l1.md`). *Reversal:* a mature
backend that covers whole-model inference and training with acceptable
resource pressure.

**D2. C2 first delivery.** The first C2 deliverable is retained **data** plus
reconstructed execution (K1: weights, cubins, layouts and request state
preserved; device resources rebuilt). Live **device-context adoption** (K2) is
a separate claim; C2 is not called complete until K2 or an equivalent
mechanism is demonstrated. Reported results always name which property they
show. *Evidence:* KHO RAM handoff passes between two 6.18.57 kernels; K1
passes on the ModelOS receiver, and retained-request kernel replacement has 15
positive guests with 120 exact continuation tokens; live adoption (K2) is rejected at
the WPR2 guard, and no source shows NVIDIA GPU state surviving kexec
(`gpu-serve/kexec.md`). *Reversal:* a working
K2 with measured resume time.

**D3. GB10 execution.** The Spark/GB10 target runs ModelOS **natively on the
host** (its own kernel on the machine), not through GPU passthrough, because
NVIDIA does not support passthrough on DGX Spark. The g485 RTX 5090
passthrough Workspace remains the development platform; the GB10 port is its
own milestone with arm64 configs and its own memory contract
([Q21], [Q27]-[Q29]). *Evidence:* NVIDIA support documentation and
`research/feasibility.md`; g485 passthrough is demonstrated end to end.
*Reversal:* an accepted passthrough method on Spark.

**D4. Isolation threat model (relaxed by quote 41: isolation is not a current requirement; this contract applies when isolation work resumes).** The first production contract covers
**untrusted tenant data with validated Model Images**: prompts, budgets,
timing, cancellation and training data are untrusted; the compiler/verifier,
the Rust core and its checked `unsafe`, the modified driver and firmware are
trusted. Arbitrary tenant-supplied native GPU code is outside the first
contract (Section 10.1). *Evidence:* the research finding that Rust alone does
not contain a GPU kernel's device-memory accesses
([motivation](research/motivation-numbers.md)) and the failed-prefill and
cancel/reuse races behind the KV-exposure incident. *Reversal:* load-time
verification extended to generated native code with its own evidence.

**D5. Acceptance numbers.** The provisional targets in Section 2.1 are adopted
as the first milestone's acceptance lines (10 % more background training at the
same tail SLO; resumed token within 1 s after controlled reinitialization and
5 s after a planned handoff; zero observed cross-tenant disclosure; all
arenas/references zero at quiescence). The two latency targets (P99 TTFT 1 s,
P99 ITL 50 ms at a declared load) stay provisional until the first GPU service
measurement sets them from data. *Evidence:* current CPU functional rates
(`minimal-serve/results.json`) are not a GPU SLO. *Reversal:* measured
numbers that make a target trivial or impossible; the change is recorded here
with the measurement.

## Direction references

Each reference opens the governing numbered list. The number, rather than a
lane's paraphrase, identifies the operator direction. Current engineering
proposals and externally verified facts are labeled separately above.

[Q1]: user-instruction.md
[Q3]: user-instruction.md
[Q8]: user-instruction.md
[Q9]: user-instruction.md
[Q10]: user-instruction.md
[Q11]: user-instruction.md
[Q12]: user-instruction.md
[Q13]: user-instruction.md
[Q14]: user-instruction.md
[Q15]: user-instruction.md
[Q16]: user-instruction.md
[Q19]: user-instruction.md
[Q20]: user-instruction.md
[Q21]: user-instruction.md
[Q22]: user-instruction.md
[Q24]: user-instruction.md
[Q25]: user-instruction.md
[Q26]: user-instruction.md
[Q27]: user-instruction.md
[Q28]: user-instruction.md
[Q29]: user-instruction.md
[Q30]: user-instruction.md
[Q32]: user-instruction.md
[Q33]: user-instruction.md
[Q34]: user-instruction.md
[Q35]: user-instruction.md
[Q36]: user-instruction.md
[Q37]: user-instruction.md
## 16. OSDI form and artifact contract (quotes 42-43)

The work is organized as an OSDI paper from now on: one thesis, three
contributions, each with a falsifiable claim, a mechanism, and an experiment
whose result is reported even when negative.

**Thesis.** A machine dedicated to models should let model execution own the
machine: the operating system's objects are model instances, requests and
training jobs, the service runs in ring 0 with no process or virtual-memory
abstraction, and the GPU path is brought up by replaying a recorded bring-up
into a modified driver instead of running libcuda.

**Contributions (to be evidenced):**

1. *The model-native OS boundary*, with a measured performance advantage over
   tuned Linux and over production serving engines on the same hardware
   (Section 0; the deciding experiments are the perf lane's baselines and the
   same-core/same-kernel ablation).
2. *GPU bring-up by record and replay without libcuda*, demonstrated end to end
   on an RTX 5090: L1 (RM API) already runs Qwen3-0.6B in a kernel-only guest;
   L2 (GSP/MMIO) measures how much of RM a replayer can replace; K measures
   Linux-then-kexec.
3. *Model state as an OS object* (C2: retained data, reconstructed execution,
   and separately live device-context adoption) with measured recovery times.

**Artifact.** The release must build and run from the public forks with one
command set, include the design, the test plan and its results, the performance
matrix, and the recording/replay tools; a reader should be able to reproduce
the kernel-only CPU service and the GPU replay acceptance on the documented
hardware. Ease of use is a deliverable, not an afterthought (quote 42).

**Engineering rule.** Every lane's implementation is audited against this
design; deviations are fixed or recorded as design changes. The audit lane
owns that loop (quote 43).

### Engine optimization baseline (quote 49, 2026-11-02)

**History.** This section records the DPS and AlpinDale work. Quote 57 moved the
baseline to SGLang production kernels, and plan version 2 dropped both engines.
The results stay, and they are not current serving candidates.

The qualified engine is Qwen DPS (`DPS_ARCH=120a`): 320/320 tokens against
the CPU/FP32 reference, 5/5 streams, one launch per request, 511.2 token/s at
128/128 B1 (medians of three warm repeats, stock Linux 615.78.08, 24 GiB
guest). SGLang reaches 757.3 in the same shape. The gap is 1.48x, so the
plan is: close it on DPS itself, then measure what the OS adds on top of the
same DPS binaries.

**Result (2026-11-02, same guest shape, stock Linux 615.78.08, B1, warm GPU
request without HTTP, TCP or tokenization).** Launch configuration only
(`static` cooperative scheduler, all 170 resident CTAs): 585.07 tok/s. Adding a
layer-major parallel prefill (`prefill_parallel`, 2..128 prompt positions,
private per-position workspaces, shared KV, mbarriers invalidated before
reuse): **740.88 tok/s**, with all five short streams at 320/320 and every
128-token warm and timed output exact. Against the static timestamp control,
time to first output goes 92.97 -> 41.60 ms (-55.3%) and the remaining 127
outputs 125.69 -> 130.34 ms (+3.7%); the gain is prompt scheduling and
weight-cache reuse, not launch elimination or an OS change. The ledger keeps
controls that passed tokens but were slower (1 weight stage, 2 scheduler
stages, 120/128/144 slots, 256/384/512 threads, attention splits 1) apart from
those that were not eligible (3 weight stages rejected by the driver, 576
threads at 246/320 tokens).

**This is not yet the design's win.** 740.88 is about 2.2% below SGLang's 757.31
at B1, and the boundaries differ: SGLang's number includes local HTTP, DPS's
does not. The target is at least 2x SGLang (quote 56), about 1515 tok/s at this
shape, with batching still to come (SGLang B4 2339, B16 6965). The 664.56 tok/s (1.3x 511.2) figure in the lane's
report was a stop condition Claude wrote into a brief; the operator did not set
it. Precision also differs: the production BF16 SGLang path matches the strict
CPU/FP32 reference on only 2 of 5 short streams, so its rate does not pass the
exact-token gate DPS passes.

**OS pair on the same binaries:** Linux 546.17 vs ModelOS 550.29 tok/s,
1792/1792 tokens each, ModelOS at `CPL 0`, `mm=none`, no libcuda: +0.755% with
clocks unlocked and boots sequential, not a causal OS speedup. Both sides run
the native-compatible wrapper, which is about 26% below the 740.88 stock path
on Linux as well, so that loss belongs to the wrapper rather than the OS.

**Batching (2026-11-02, `844d374`, `44ef113`).** Paged DPS with continuous
admission and cancellation matches 40,356/40,356 tokens. Warm stock Linux
output tok/s including prefill, without HTTP or TCP, three-repeat medians:

| Input/output | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| 128/128 | 622.2 | 1160.2 | 1300.0 |
| 64/1 | 43.6 | 46.0 | 46.5 |
| 512/128 | 355.1 | 501.4 | 538.6 |
| 1024/128 | 220.6 | 274.0 | 290.1 |

For comparison, SGLang at 128/128 with local HTTP is 757/2339/6965. The batched
B1 regresses from the retained 740.88 sequential control. On one
native-compatible cubin, Linux to ModelOS is 656.7 -> 662.1 at B4 and 703.1 ->
705.4 at B16 (128/128), and all eight paired cells differ by under 1%. More
sequences in flight therefore did not expose an OS cost in this engine. That
path is also about 45% below stock DPS at 128/128 B4 and B16 on Linux itself,
the largest known gap between what ModelOS can run and what the GPU can do, and
it is a loader limit rather than a result about OS structure.

**Prefill-only (quote 50, [matrix](perf/prefill-matrix.md)).** At B1 with
loopback HTTP, SGLang and vLLM reach about 66,000 prompt token/s at 512/1 (TTFT
about 7.4 ms) and 89,000-97,000 at 4096/1 (TTFT 42-45 ms). The current ModelOS
image does not accept a 4096-token input. SGLang's 64/1 is 145-179.5 output tok/s across runs;
ModelOS's production path over TCP is 388.53.

**Tiered offload (quotes 52-53, [report](perf/resident-experts.md)).** The
NVFP4 Flash-Next repack is 73.08 GB experts, 10.08 GB other weights and a
51.20 GB N-gram table, so its experts alone exceed 32 GiB RAM + 32 GiB VRAM. An
IQ2_XS build (35.45 GB experts) with experts resident and N-gram rows read on
demand runs on unchanged llama.cpp b12032: 2048/16 at concurrency 4 gives 7.62
output tok/s and 5.07 s TTFT P50, warm table, 12 CPU threads. These gains are
Linux memory-policy tuning, not an OS win, and the quality comparison against
BF16 is still pending. This scene has not yet been run on ModelOS.

**TCP service engine (2026-11-02, `2ad10dc`).** The strict TCP build now selects
the qualified AlpinDale hybrid: 13,852/13,852 tokens, 304/304 releases, every
timed request inside the SLO, `CPL 0`, `mm=none`, no libcuda, built-in RM adapter
retained. B1 parity with SGLang is not a win: the acceptance line is unchanged,
no OS attribution exists, and the reference-engine choice between this hybrid
and DPS stays open until the same-boundary comparison in the mega lane's report.

**2x target (quote 56, [measured ledger](perf/2x-ledger.md)).** Measured streaming
read peak on this GPU is 1704.9 GB/s. At BF16, HTTP boundary, best eligible SGLang
setting:

| 128/128 | SGLang tok/s | 2x tok/s | DRAM read per step | Read-only ceiling tok/s |
| --- | ---: | ---: | ---: | ---: |
| B1 | 754.9 | 1515 | 1.143 GB | 1491 |
| B4 | 2393.6 | 4787 | 1.253 GB | 5445 |
| B16 | 7159.6 | 14,319 | 1.431 GB | 19,084 |

So 2x at B1 is above the ceiling while every step reads all weights. It would need
fewer bytes per step, for example an exact argmax that avoids scanning the whole tied
311 MB head, which is untested and applies to greedy decoding only. Lower precision
counts only against SGLang at the same precision. First result on the production
baseline: replacing the transformer's cuBLAS GEMM with the existing Triton
implementation gives 8396 tok/s at B16 against a matched control of 6847, 7168/7168
tokens exact. Further existing-kernel work reached 760/2808/9211
tok/s at B1/B4/B16 (`4a73ccb`). The B16 step is 1.522 ms and reads 1.548 GB: main GEMM 0.768
ms with 0.881 GB, attention 0.317 ms with 0.352 GB, head 0.189 ms with 0.311 GB, node gaps
0.037 ms. The main GEMM already reads the weights about once per step. With other costs
unchanged, even running GEMM and attention at the measured bandwidth peak gives a budget of
about 11,681 tok/s, so exact BF16 on this path does not reach 2x at B16, and B1 is above its
ceiling. An exact head without a full scan works but is slower (517 against 760 tok/s at B1),
and STANDALONE fails the exact gate. This is a conditional budget, not a proof for all
designs. SGLang's B64 is not the limit it appeared to be: with explicit graph buckets 1/4/16/64, stock
SGLang measures 14,070 at B32 and 21,289 at B64, so the earlier 6956 was a configuration
result and must not be used as the 2x denominator until explained. SLO goodput under real
arrivals is still unmeasured. Every OS pair so
far differs by under 1%, so any 2x reached today would be a kernel or application-stack gain,
not an OS gain, and is reported as such (quote 46).

Optimization work is done on our fork `yunwei37/qwen_megakernel` (or
`serve/megakernel/` patches when a fork is unnecessary), with upstream first
as the reference, and every candidate gated by exact-token equality before
its speed counts. Known candidate levers, to be validated rather than
assumed: the measured configuration uses CLC with 170 SMs, 320 threads/block,
81,664 B shared memory and two weight stages; B16 is unsupported, so batching
is itself an optimization; per-token prefill is one launch per request.
